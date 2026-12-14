from typing import Any
from math import pi
import time

from .config_openarm_vr import OpenArmVRConfig
from lerobot.teleoperators import Teleoperator
from ._server import StereoCameraStreamTrack, VRApplication, VROpenArmRetargeter
import numpy
import pynput

class OpenArmVR(Teleoperator):
    config_class = OpenArmVRConfig
    name = "openarm_vr"
    _MAX_LIFTER_HEIGHT = 300.0  # mm
    _DEFAULT_HFOV = 81.0
    # Alignment ends when all joints and grippers are within this angle [rad] of the controllers (5 deg, as with the KER)
    _ALIGN_TOLERANCE = numpy.deg2rad(5.0)
    # Speed [rad/s] at which the arms approach the controllers during alignment (15 deg/s, as with the KER)
    _ALIGN_VELOCITY = numpy.deg2rad(15.0)
    # Time constant [s] of the low-pass filter after alignment (a gain of 0.3 per step at 30 fps)
    _SMOOTHING_TIME = 0.093
    # Speed [mm/s] of the lifter with the left thumbstick fully tilted (0.3 mm per step at 30 fps)
    _LIFTER_SPEED = 9.0
    # Upper limit [s] of the time between steps, so that a stall in the loop does not make a jump
    _MAX_STEP_TIME = 0.1

    def __init__(self, config: OpenArmVRConfig):
        super().__init__(config)
        self._config = config
        self._stream = StereoCameraStreamTrack()
        self._app = VRApplication(self._stream, config.port)
        self._retargeter = VROpenArmRetargeter()
        self._pre_action: numpy.ndarray | None = None
        self._aligned = False
        self._aligning = False
        self._keyboard = pynput.keyboard.Controller()
        self._pre_buttons: dict = {}
        self._last_step: float | None = None

    @property
    def action_features(self) -> dict:
        return {
            "left_joint_1.pos": float,
            "left_joint_2.pos": float,
            "left_joint_3.pos": float,
            "left_joint_4.pos": float,
            "left_joint_5.pos": float,
            "left_joint_6.pos": float,
            "left_joint_7.pos": float,
            "left_gripper.pos": float,
            "right_joint_1.pos": float,
            "right_joint_2.pos": float,
            "right_joint_3.pos": float,
            "right_joint_4.pos": float,
            "right_joint_5.pos": float,
            "right_joint_6.pos": float,
            "right_joint_7.pos": float,
            "right_gripper.pos": float,
            "lifter.pos": float
        }

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return True if self._app.motion else False

    def connect(self, calibrate: bool = True) -> None:
        self._app.run_app()
        self.configure()

    def disconnect(self) -> None:
        self._app.stop()

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        print("Waiting for a VR session. If already in one, press the Y button to reconnect...")
        while not self._app.motion:
            time.sleep(0.1)
        print("VR session started. Hold both grip buttons to move the robot.")

    def get_action(self) -> dict[str, Any]:
        if not self.is_connected:
            raise ConnectionError(f"{self} is not connected.")

        # Scale the filter and the lifter by the measured time so that they do not depend on --fps
        now = time.monotonic()
        dt = 0.0 if self._last_step is None else min(now - self._last_step, self._MAX_STEP_TIME)
        self._last_step = now

        motion = self._app.motion

        if "hand" in motion["leftController"]["profileId"] or "hand" in motion["rightController"]["profileId"]:
            print("Hand profile detected.")
            self._aligned = self._aligning = False
            return self._to_action(self._pre_action)

        buttons = {
            pynput.keyboard.Key.left: bool(motion["rightController"]["components"]["b-button"]["value"]),
            pynput.keyboard.Key.right: bool(motion["rightController"]["components"]["a-button"]["value"]),
            pynput.keyboard.Key.esc: bool(motion["leftController"]["components"]["x-button"]["value"]),
        }
        for key, pressed in buttons.items():
            if pressed and not self._pre_buttons.get(key, False):
                self._keyboard.tap(key)
        self._pre_buttons = buttons

        # Move only while both grip buttons are held, so that releasing either one stops the arms
        if all(motion[side]["components"]["xr-standard-squeeze"]["value"] > 0.5
               for side in ("leftController", "rightController")):
            arm_action = self._retargeter.retarget(motion, self._pre_action, None)
            # Hold the previous action for this step if the IK fails (e.g. an invalid controller pose)
            if arm_action is None:
                return self._to_action(self._pre_action)
            # The retargeter solves only the arms. The grippers follow the triggers
            for index, side, open_position, closed_position in (
                (7, "leftController", self._config.left_gripper_open, self._config.left_gripper_closed),
                (15, "rightController", self._config.right_gripper_open, self._config.right_gripper_closed),
            ):
                trigger = motion[side]["components"]["xr-standard-trigger"]["value"]
                arm_action[index] = numpy.deg2rad(numpy.interp(trigger, [0, 1], [open_position, closed_position]))
            delta = arm_action - self._pre_action[:-1]
            if not self._aligned and numpy.abs(delta).max() < self._ALIGN_TOLERANCE:
                self._aligned = True
                print("VR controller aligned with robot arm. You can now move the robot.")
            if self._aligned:
                gain = 1.0 - numpy.exp(-dt / self._SMOOTHING_TIME)
                arm_action = self._pre_action[:-1] + gain * delta
            else:
                if not self._aligning:
                    self._aligning = True
                    print("Aligning the robot arm with the VR controller. Keep the controllers still.")
                step = self._ALIGN_VELOCITY * dt
                arm_action = self._pre_action[:-1] + numpy.clip(delta, -step, step)
            # The lifter is not filtered, as the filter would scale its speed. It stays still during alignment
            lifter_action = self._pre_action[-1]
            if self._aligned:
                y_axis = motion["leftController"]["components"]["xr-standard-thumbstick"]["axes"]["y"]
                y_axis = y_axis if abs(y_axis) > 0.1 else 0.0
                lifter_action -= y_axis * self._LIFTER_SPEED * dt
                lifter_action = max(0.0, min(self._MAX_LIFTER_HEIGHT, lifter_action))
            action = numpy.append(arm_action, lifter_action)
            self._pre_action = action
        else:
            self._aligned = self._aligning = False
            action = self._pre_action

        return self._to_action(action)

    def _to_action(self, action: numpy.ndarray) -> dict[str, Any]:
        # Joints are in rad internally, but the lifter is in mm
        values = numpy.rad2deg(action[:-1]).tolist() + [float(action[-1])]
        return dict(zip(self.action_features.keys(), values))

    def send_feedback(self, feedback: dict[str, Any]) -> dict[str, Any]:
        if self._pre_action is None:
            joints = [v for k, v in feedback.items() if ".pos" in k and k != "lifter.pos"]
            lifter = feedback.get("lifter.pos", 0.0)  # mm
            self._pre_action = numpy.append(numpy.deg2rad(joints), lifter)

        stereo = feedback.get("head_stereo")
        intrinsics = feedback.get("head_stereo_intrinsics")
        if stereo is None:
            return feedback
        height, width = stereo.shape[0], stereo.shape[1] // 2
        if intrinsics is None:
            f = width / 2 / numpy.tan(numpy.deg2rad(self._DEFAULT_HFOV) / 2)
            intrinsics = (f, f, width / 2, height / 2)
        self._stream.frame = stereo
        fx, fy, cx, cy = (float(v) for v in intrinsics)
        self._app.camera_info = {
            "width": width,
            "height": height,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
        }

        return feedback
