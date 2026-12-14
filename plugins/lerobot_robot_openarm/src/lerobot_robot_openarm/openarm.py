import atexit
import time
from functools import partial

import cv2
import numpy
from lerobot.lerobot_types import RobotObservation
from lerobot.utils import check_if_not_connected, check_if_already_connected
from .config_openarm import WAYPOINT_KEYS, OpenArmConfig
from .velocity_limiter import VelocityLimiter
from lerobot.robots.openarm_follower import OpenArmFollower
from lerobot.robots.bi_openarm_follower import BiOpenArmFollower

class OpenArm(BiOpenArmFollower):
    
    config_class = OpenArmConfig
    name = "openarm"
    left_arm: OpenArmFollower
    right_arm: OpenArmFollower

    def __init__(self, config: OpenArmConfig):
        super().__init__(config)
        self.config = config
        for arm in (self.left_arm, self.right_arm):
            arm.configure = partial(self._configure_arm, arm)
        self._velocity_limiter = self._make_velocity_limiter(config)

    @staticmethod
    def _make_velocity_limiter(config: OpenArmConfig) -> VelocityLimiter | None:
        if config.max_velocity is None:
            return None
        max_velocity = config.max_velocity
        if isinstance(max_velocity, (int, float)):
            max_velocity = [max_velocity] * 8
        if len(max_velocity) != 8:
            raise ValueError(f"max_velocity must have 8 values (joint_1..7, gripper), got {len(max_velocity)}.")
        names = [f"joint_{j+1}.pos" for j in range(7)] + ["gripper.pos"]
        return VelocityLimiter(
            {f"{side}_{name}": float(v) for side in ("left", "right") for name, v in zip(names, max_velocity)},
            config.soft_start_time_s,
        )

    @staticmethod
    def _configure_arm(arm: OpenArmFollower) -> None:
        # OpenArmFollower.configure() disables and re-enables torque, which makes
        # the motors limp and drops arms that are holding a pose. Only enable here.
        arm.bus.configure_motors()
        # The handshake caches bogus states (+pmax), so refresh them with real ones.
        arm.bus.sync_read("Present_Position")

    def _unprefix_depth(self, name: str) -> str:
        # BiOpenArmFollower keeps top-level camera keys unprefixed, but not their depth keys.
        # Remove this once lerobot/robots/bi_openarm_follower handles the depth keys too.
        if name.endswith("_depth") and name.removeprefix("left_").removesuffix("_depth") in self._top_level_cam_keys:
            return name.removeprefix("left_")
        return name

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        features = {}
        for name, value in super()._cameras_ft.items():
            name = self._unprefix_depth(name)
            if name == "head_stereo_depth":
                # Depth is only for the left image
                features["head_depth"] = (value[0], value[1] // 2, value[2])
            elif name == "head_stereo":
                value = (value[0], value[1] // 2, value[2])
                features["head_left"] = value
                if self.config.stereo_output == "both":
                    features["head_right"] = value
            else:
                features[name] = value
        if self.config.image_output_size is not None:
            if isinstance(self.config.image_output_size, int):
                short_size = self.config.image_output_size
                features = {
                    name: (
                        round(short_size * value[0] / min(value[0], value[1])),
                        round(short_size * value[1] / min(value[0], value[1])),
                        value[2]
                    )
                    for name, value in features.items()
                }
            else:
                out_h, out_w = self.config.image_output_size
                features = {name: (out_h, out_w, value[2]) for name, value in features.items()}
        return features

    @property
    def action_features(self) -> dict[str, type]:
        # With use_velocity_and_torque, .vel and .torque are observations only; commands are positions.
        return {name: ft for name, ft in self._motors_ft.items() if name.endswith(".pos")}

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        obs = {}
        stereo = None
        for name, value in super().get_observation().items():
            name = self._unprefix_depth(name)
            if name == "head_stereo_depth":
                obs["head_depth"] = value
            elif name == "head_stereo":
                stereo = value
                obs["head_left"] = value[:, :value.shape[1] // 2]
                if self.config.stereo_output == "both":
                    obs["head_right"] = value[:, value.shape[1] // 2:]
            else:
                obs[name] = value
        if self.config.image_output_size is not None:
            obs = {
                name: self._crop_resize(value, cv2.INTER_NEAREST if name.endswith("_depth") else cv2.INTER_AREA)
                if isinstance(value, numpy.ndarray) and value.ndim == 3 else value
                for name, value in obs.items()
            }
        # The full stereo image and intrinsics are for VR feedback and not part of observation_features
        if stereo is not None:
            obs["head_stereo"] = stereo
            intrinsics = getattr(self.cameras["head_stereo"], "intrinsics", None)
            if intrinsics is not None:
                obs["head_stereo_intrinsics"] = intrinsics
        return obs

    def _crop_resize(self, image: numpy.ndarray, interpolation: int = cv2.INTER_AREA) -> numpy.ndarray:
        """Center-crop to the target aspect ratio, then resize."""
        h, w = image.shape[:2]

        if isinstance(self.config.image_output_size, int):
            scale = self.config.image_output_size / min(h, w)
            resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=interpolation)
        else:
            out_h, out_w = self.config.image_output_size
            scale = min(h / out_h, w / out_w)
            crop_h, crop_w = round(out_h * scale), round(out_w * scale)
            top, left = (h - crop_h) // 2, (w - crop_w) // 2
            cropped = image[top:top + crop_h, left:left + crop_w]
            resized = cv2.resize(cropped, (out_w, out_h), interpolation=interpolation)
        # cv2.resize drops the channel axis of single-channel images
        return resized.reshape(*resized.shape[:2], image.shape[2])

    @check_if_already_connected
    def connect(self, calibrate: bool = False) -> None:
        atexit.register(self._cleanup)
        super().connect(calibrate)
        if self._velocity_limiter is not None:
            self._velocity_limiter.reset(self._read_present_position())
        self._move_to_start()
        if self._velocity_limiter is not None:
            # Soft-start the first command after the waypoints (e.g. the first policy action)
            self._velocity_limiter.reset(self._velocity_limiter.position)

    @check_if_not_connected
    def disconnect(self) -> None:
        self._move_to_end()
        super().disconnect()
        atexit.unregister(self._cleanup)

    def _move_to_start(self) -> None:
        """Move from the present pose through the waypoints at startup."""
        self._traverse(self.config.waypoints)

    def _move_to_end(self) -> None:
        """Move back through the waypoints at shutdown."""
        self._traverse(list(reversed(self.config.waypoints)))

    def _cleanup(self) -> None:
        if self.is_connected:
            self.disconnect()
            return
        for arm in (self.left_arm, self.right_arm):
            if arm.bus.is_connected:
                arm.bus.disconnect(arm.config.disable_torque_on_disconnect)
            for cam in arm.cameras.values():
                if cam.is_connected:
                    cam.disconnect()

    def _traverse(self, waypoints: list[list[float]]) -> None:
        if not waypoints:
            return
        obs = self.get_observation()
        start = [obs[key] for key in WAYPOINT_KEYS]
        path = [start, *waypoints]
        for i in range(len(path) - 1):
            self._move(path[i], path[i + 1], self.config.waypoint_time_s)

    def _move(self, x0, xf, tf):
        x0, xf = numpy.array(x0), numpy.array(xf)
        for t in numpy.linspace(0, 1, int(tf * 60)):
            x = x0 + (xf - x0) * (6*t**5-15*t**4+10*t**3)
            self.send_action({key: float(v) for key, v in zip(WAYPOINT_KEYS, x)})
            time.sleep(1/60)

    def _read_present_position(self) -> dict[str, float]:
        """Present positions keyed like actions."""
        return {
            f"{side}_{motor}.pos": value
            for side, arm in (("left", self.left_arm), ("right", self.right_arm))
            for motor, value in arm.bus.sync_read("Present_Position").items()
        }

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        if self._velocity_limiter is None:
            return super().send_action(action)
        sent = super().send_action(self._velocity_limiter(action))
        # Track the command after joint-limit clipping so the limiter does not drift outside the limits
        self._velocity_limiter.update(sent)
        return sent
