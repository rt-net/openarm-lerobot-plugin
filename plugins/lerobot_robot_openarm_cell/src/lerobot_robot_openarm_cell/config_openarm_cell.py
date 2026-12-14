from dataclasses import dataclass, field
from pathlib import Path

from lerobot.cameras import CameraConfig
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot_robot_openarm import OpenArmConfig, default_cameras


@dataclass
class LifterConfig:
    port: str = "can2"
    use_can_fd: bool = True
    # Height [mm] that the lifter moves to after homing at startup, from 0 (bottom) to 300.
    initial_height: float = 0.0


def _default_cameras() -> dict[str, CameraConfig]:
    return default_cameras() | {
        "ceiling": OpenCVCameraConfig(
            index_or_path=Path("/dev/camera_ceiling"), fps=30, width=960, height=600, fourcc="YUYV"
        )
    }


@OpenArmConfig.register_subclass("openarm_cell")
@dataclass
class OpenArmCellConfig(OpenArmConfig):
    cameras: dict[str, CameraConfig] = field(default_factory=_default_cameras)
    # The arms always pass through the safe pose for moving the lifter, which is the last default
    # waypoint of OpenArmConfig, so no waypoints by default.
    waypoints: list[list[float]] = field(default_factory=list)
    lifter_config: LifterConfig = field(default_factory=LifterConfig)
