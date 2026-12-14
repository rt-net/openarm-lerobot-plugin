from dataclasses import dataclass

from lerobot.cameras import CameraConfig


@CameraConfig.register_subclass("zed")
@dataclass
class ZedCameraConfig(CameraConfig):
    """
    ZED SDKで読み込むステレオカメラの設定です。widthとheightは左右の画像を並べたサイズ（例：2560x720）です。
    """

    serial_number: int | None = None
    use_depth: bool = False
    # sl.DEPTH_MODE name used when use_depth is True
    depth_mode: str = "NEURAL_PLUS"
    depth_minimum_distance: float = 0.15
    fill_depth: bool = True

    def __post_init__(self) -> None:
        if self.use_depth and self.depth_mode == "NONE":
            raise ValueError("depth_mode must not be NONE when use_depth is True.")
