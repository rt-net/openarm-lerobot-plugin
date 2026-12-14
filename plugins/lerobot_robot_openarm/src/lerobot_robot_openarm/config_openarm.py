from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from lerobot.cameras import CameraConfig
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots import RobotConfig
from lerobot.robots.bi_openarm_follower import BiOpenArmFollowerConfig
from lerobot.robots.openarm_follower import OpenArmFollowerConfigBase

# Order of the values in a waypoint, the same as in actions and observation.state
WAYPOINT_KEYS = [
    f"{side}_{motor}.pos"
    for side in ("left", "right")
    for motor in [f"joint_{j}" for j in range(1, 8)] + ["gripper"]
]

# Defaults for OpenArm 2.0. They live on the arm classes and not in default factories of
# OpenArmConfig, because draccus builds a nested config from the class defaults when only
# some of its fields are given (e.g. --robot.left_arm_config.port).
_POSITION_KP = [70.0, 70.0, 70.0, 60.0, 10.0, 10.0, 10.0, 5.0]
_POSITION_KD = [2.75, 2.5, 2.0, 2.0, 0.7, 0.6, 0.5, 0.1]


@dataclass
class OpenArmLeftArmConfig(OpenArmFollowerConfigBase):
    port: str = "can1"
    joint_limits: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "joint_1": (-200.0, 80.0),
            "joint_2": (-190.0, 10.0),
            "joint_3": (-90.0, 90.0),
            "joint_4": (0.0, 140.0),
            "joint_5": (-90.0, 90.0),
            "joint_6": (-45.0, 45.0),
            "joint_7": (-90.0, 90.0),
            "gripper": (-10.0, 45.0),
        }
    )
    position_kp: list[float] = field(default_factory=lambda: list(_POSITION_KP))
    position_kd: list[float] = field(default_factory=lambda: list(_POSITION_KD))


@dataclass
class OpenArmRightArmConfig(OpenArmFollowerConfigBase):
    port: str = "can0"
    joint_limits: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "joint_1": (-80.0, 200.0),
            "joint_2": (-10.0, 190.0),
            "joint_3": (-90.0, 90.0),
            "joint_4": (0.0, 140.0),
            "joint_5": (-90.0, 90.0),
            "joint_6": (-45.0, 45.0),
            "joint_7": (-90.0, 90.0),
            "gripper": (-45.0, 10.0),
        }
    )
    position_kp: list[float] = field(default_factory=lambda: list(_POSITION_KP))
    position_kd: list[float] = field(default_factory=lambda: list(_POSITION_KD))


def default_cameras() -> dict[str, CameraConfig]:
    """Cameras of OpenArm 2.0 under the names given by the udev rules.

    The head stereo camera is optional and left out when /dev/camera_head_stereo does not exist.
    """
    cameras = {
        "head_stereo": OpenCVCameraConfig(
            index_or_path=Path("/dev/camera_head_stereo"),
            fps=30,
            width=2560,
            height=720,
            fourcc="YUYV",
        ),
        "wrist_left": OpenCVCameraConfig(
            index_or_path=Path("/dev/camera_wrist_left"),
            fps=30,
            width=960,
            height=600,
            fourcc="YUYV",
        ),
        "wrist_right": OpenCVCameraConfig(
            index_or_path=Path("/dev/camera_wrist_right"),
            fps=30,
            width=960,
            height=600,
            fourcc="YUYV",
        ),
    }
    if not cameras["head_stereo"].index_or_path.exists():
        cameras.pop("head_stereo")
    return cameras


@RobotConfig.register_subclass("openarm")
@dataclass
class OpenArmConfig(BiOpenArmFollowerConfig):
    left_arm_config: OpenArmLeftArmConfig = field(default_factory=OpenArmLeftArmConfig)
    right_arm_config: OpenArmRightArmConfig = field(
        default_factory=OpenArmRightArmConfig
    )
    cameras: dict[str, CameraConfig] = field(default_factory=default_cameras)
    # Joint positions [deg] that the arms pass through at startup. Each waypoint has 16 values:
    # left joint_1..7, left gripper, right joint_1..7, right gripper. At shutdown, the arms pass
    # through them in reverse order and end at the first one.
    waypoints: list[list[float]] = field(
        default_factory=lambda: [
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 100, 0, 0, 0, 0, 0, 0, 0, 100, 0, 0, 0, 0],
        ]
    )
    # Time [s] to move between consecutive waypoints at startup and shutdown.
    waypoint_time_s: float = 5.0
    image_output_size: int | tuple[int, int] | None = 224
    # Images recorded from the stereo camera named head_stereo (side-by-side):
    # "left" records head_left, "both" records head_left and head_right.
    stereo_output: Literal["left", "both"] = "left"
    # Max velocity of position commands [deg/s] for joint_1..7 and gripper (a float applies
    # to all of them). None disables the limit.
    max_velocity: float | list[float] | None = field(
        default_factory=lambda: [150.0] * 7 + [280.0]
    )
    # Time [s] to ramp the velocity limit up from 0 when commands start or resume.
    soft_start_time_s: float = 2.0

    def __post_init__(self) -> None:
        super().__post_init__()
        for i, waypoint in enumerate(self.waypoints):
            if len(waypoint) != len(WAYPOINT_KEYS):
                raise ValueError(
                    f"waypoints[{i}] has {len(waypoint)} values, but needs {len(WAYPOINT_KEYS)}: "
                    + ", ".join(WAYPOINT_KEYS)
                )
