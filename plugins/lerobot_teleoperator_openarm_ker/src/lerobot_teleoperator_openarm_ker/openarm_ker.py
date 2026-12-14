import logging
import time
from typing import Any

import numpy
from lerobot.teleoperators import Teleoperator
from lerobot.utils import check_if_already_connected, check_if_not_connected
from openarm_ker import KERStream
from openarm_ker.ker_stream import CMD_STREAM

from .config_openarm_ker import OpenArmKERConfig

logger = logging.getLogger(__name__)

# The robot moves only while both triggers are pulled beyond this angle [deg]
_TRIGGER_THRESHOLD = 10.0
# Trigger angles [deg] mapped to the open and closed gripper positions. The play below the first keeps the gripper open
_TRIGGER_RANGE = [30.0, 60.0]
# Alignment ends when all joints and grippers are within this angle [deg] of the KER
_ALIGN_TOLERANCE = 5.0
# Speed [deg/s] at which the arms approach the KER during alignment
_ALIGN_VELOCITY = 15.0
# Time constant [s] of the low-pass filter after alignment (a gain of 0.3 per step at 30 fps)
_SMOOTHING_TIME = 0.093
# Upper limit [s] of the time between steps, so that a stall in the loop does not make a jump
_MAX_STEP_TIME = 0.1
# Data older than this [s] is treated as a lost connection
_DATA_TIMEOUT = 0.1
# KER firmware versions the plugin supports. Firmware 2.1.0 replaced the "errors" field (bool x 16) with
# "error_mask" (uint16, bit i is CH(i+1)) and added "seq"
_SUPPORTED_FIRMWARE = ("2.0.0", "2.1.0")


class OpenArmKER(Teleoperator):

    config_class = OpenArmKERConfig
    name = "openarm_ker"

    def __init__(self, config: OpenArmKERConfig):
        super().__init__(config)
        self._config = config
        self._stream: KERStream | None = None
        self._pre_action: numpy.ndarray | None = None
        self._aligned = False
        self._last_timestamp: int | None = None
        self._last_update = 0.0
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
            "lifter.pos": float,
        }

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._stream is not None and self._stream.is_connected

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self._stream = KERStream()
        self._stream.connect()
        try:
            self._check_firmware()
        except Exception:
            self._stream.close()
            raise
        self.configure()

    def _check_firmware(self) -> None:
        firmware = self._stream.metadata.get("fw", "unknown")
        keys = {field["key"] for field in self._stream.fields}
        if not {"timestamp", "angles"} <= keys or not keys & {"errors", "error_mask"}:
            raise RuntimeError(
                f"OpenArm KER firmware {firmware} sends unsupported fields {sorted(keys)}. "
                f"Supported firmware: {', '.join(_SUPPORTED_FIRMWARE)}."
            )
        if firmware not in _SUPPORTED_FIRMWARE:
            logger.warning(
                f"OpenArm KER firmware {firmware} has not been tested. "
                f"Supported firmware: {', '.join(_SUPPORTED_FIRMWARE)}."
            )

    def disconnect(self) -> None:
        if self._stream is not None:
            self._stream.close()

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        self._stream.send_command(CMD_STREAM)
        logger.info(
            "OpenArm KER connected. Pull both triggers to align the arms with the KER."
        )

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        if self._pre_action is None:
            joints = [
                v for k, v in feedback.items() if ".pos" in k and k != "lifter.pos"
            ]
            lifter = feedback.get("lifter.pos", 0.0)
            self._pre_action = numpy.append(joints, lifter)

    @check_if_not_connected
    def get_action(self) -> dict[str, Any]:
        if self._pre_action is None:
            raise RuntimeError(f"Call send_feedback(observation) before get_action().")

        # Scale the alignment and the filter by the measured time so that they do not depend on --fps
        now = time.monotonic()
        dt = 0.0 if self._last_step is None else min(now - self._last_step, _MAX_STEP_TIME)
        self._last_step = now

        data = self._stream.latest()
        if self._is_valid(data):
            left_trigger = abs(data["angles"][15])
            right_trigger = abs(data["angles"][7])
        else:
            left_trigger = right_trigger = 0.0

        if left_trigger > _TRIGGER_THRESHOLD and right_trigger > _TRIGGER_THRESHOLD:
            action = numpy.concatenate([data["angles"][8:], data["angles"][:8], self._pre_action[-1:]])
            action[7] = self._gripper_position(left_trigger, self._config.left_gripper_open, self._config.left_gripper_closed)
            action[15] = self._gripper_position(right_trigger, self._config.right_gripper_open, self._config.right_gripper_closed)
            delta = action - self._pre_action
            if not self._aligned and numpy.all(numpy.abs(delta) < _ALIGN_TOLERANCE):
                logger.info("The arms are aligned. Teleoperation started.")
                self._aligned = True
            if self._aligned:
                gain = 1.0 - numpy.exp(-dt / _SMOOTHING_TIME)
                action = gain * action + (1.0 - gain) * self._pre_action
            else:
                step = _ALIGN_VELOCITY * dt
                action = self._pre_action + numpy.clip(delta, -step, step)
        else:
            self._aligned = False
            action = self._pre_action

        self._pre_action = action
        keys = self.action_features.keys()

        return dict(zip(keys, action.tolist()))

    @staticmethod
    def _gripper_position(trigger: float, open_position: float, closed_position: float) -> float:
        return float(numpy.interp(trigger, _TRIGGER_RANGE, [open_position, closed_position]))

    def _is_valid(self, data: dict[str, Any] | None) -> bool:
        if data is None:
            return False
        now = time.monotonic()
        if data["timestamp"] != self._last_timestamp:
            self._last_timestamp = data["timestamp"]
            self._last_update = now
        if now - self._last_update > _DATA_TIMEOUT:
            return False
        if "error_mask" in data:
            if data["error_mask"]:
                return False
        elif any(data["errors"]):
            return False
        return True
