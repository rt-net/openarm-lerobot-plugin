import logging
import time
from threading import Event, Lock, Thread
from typing import Any

import cv2
import numpy
from lerobot.cameras import Camera
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from .config_zed import ZedCameraConfig

logger = logging.getLogger(__name__)

_RESOLUTIONS = {
    (4416, 1242): "HD2K",
    (3840, 1080): "HD1080",
    (2560, 720): "HD720",
    (1344, 376): "VGA",
}


class ZedCamera(Camera):
    """
    ZED SDKでステレオカメラを読み込むカメラです。平行化済みの左右の画像（RGB）を並べて返します。
    use_depthがTrueの場合は、左画像に対応する深度をread_latest_depth()で取得できます。
    """

    def __init__(self, config: ZedCameraConfig):
        super().__init__(config)
        self.config = config
        if (self.width, self.height) not in _RESOLUTIONS:
            raise ValueError(f"Unsupported ZED resolution {self.width}x{self.height}: {list(_RESOLUTIONS)}")
        self.use_depth = config.use_depth
        self.intrinsics: numpy.ndarray | None = None
        """左画像の内部パラメータ [fx, fy, cx, cy] です。"""
        self._zed = None
        self._thread: Thread | None = None
        self._stop_event = Event()
        self._new_frame_event = Event()
        self._lock = Lock()
        self._latest: tuple[numpy.ndarray, numpy.ndarray | None, float] | None = None
        self._returned_depth: numpy.ndarray | None = None

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.config.serial_number})"

    @property
    def is_connected(self) -> bool:
        return self._zed is not None and self._zed.is_opened()

    @staticmethod
    def find_cameras() -> list[dict[str, Any]]:
        import pyzed.sl as sl

        return [
            {"name": str(device.camera_model), "type": "ZED", "id": device.serial_number}
            for device in sl.Camera.get_device_list()
        ]

    @check_if_already_connected
    def connect(self, warmup: bool = True) -> None:
        import pyzed.sl as sl

        params = sl.InitParameters(
            camera_resolution=getattr(sl.RESOLUTION, _RESOLUTIONS[(self.width, self.height)]),
            camera_fps=self.fps or 30,
            depth_mode=getattr(sl.DEPTH_MODE, self.config.depth_mode if self.use_depth else "NONE"),
            depth_minimum_distance=self.config.depth_minimum_distance,
            coordinate_units=sl.UNIT.METER,
        )
        if self.config.serial_number is not None:
            params.set_from_serial_number(self.config.serial_number)
        zed = sl.Camera()
        err = zed.open(params)
        if err != sl.ERROR_CODE.SUCCESS:
            raise ConnectionError(f"{self} failed to open: {err}")
        self._zed = zed
        left = zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
        self.intrinsics = numpy.array([left.fx, left.fy, left.cx, left.cy])

        self._stop_event.clear()
        self._new_frame_event.clear()
        self._thread = Thread(target=self._read_loop, name=f"{self}_read_loop", daemon=True)
        self._thread.start()
        if warmup and not self._new_frame_event.wait(5.0):
            self.disconnect()
            raise ConnectionError(f"{self} failed to capture frames during warmup.")

    def _read_loop(self) -> None:
        import pyzed.sl as sl

        runtime = sl.RuntimeParameters(enable_fill_mode=self.config.fill_depth)
        image = sl.Mat()
        depth = sl.Mat()
        while not self._stop_event.is_set():
            err = self._zed.grab(runtime)
            if err != sl.ERROR_CODE.SUCCESS:
                logger.warning(f"{self} grab failed: {err}")
                time.sleep(0.01)
                continue
            self._zed.retrieve_image(image, sl.VIEW.SIDE_BY_SIDE)
            rgb = cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2RGB)
            depth_array = None
            if self.use_depth:
                # uint16 millimetres with invalid pixels as 0, the same as RealSense
                self._zed.retrieve_measure(depth, sl.MEASURE.DEPTH_U16_MM)
                depth_array = depth.get_data().reshape(self.height, self.width // 2, 1).copy()
            with self._lock:
                self._latest = (rgb, depth_array, time.perf_counter())
            self._new_frame_event.set()

    @check_if_not_connected
    def read(self) -> numpy.ndarray:
        self._new_frame_event.clear()
        return self.async_read(timeout_ms=1000)

    @check_if_not_connected
    def async_read(self, timeout_ms: float = 200) -> numpy.ndarray:
        if not self._new_frame_event.wait(timeout_ms / 1000):
            raise TimeoutError(f"{self} timed out waiting for a frame after {timeout_ms} ms.")
        with self._lock:
            image, self._returned_depth, _ = self._latest
            self._new_frame_event.clear()
        return image

    @check_if_not_connected
    def read_latest(self, max_age_ms: int = 500) -> numpy.ndarray:
        with self._lock:
            if self._latest is None:
                raise RuntimeError(f"{self} has not captured any frames yet.")
            image, self._returned_depth, timestamp = self._latest
        age_ms = (time.perf_counter() - timestamp) * 1000
        if age_ms > max_age_ms:
            raise TimeoutError(f"{self} latest frame is too old: {age_ms:.1f} ms.")
        return image

    @check_if_not_connected
    def read_latest_depth(self) -> numpy.ndarray:
        """
        直前にread系のメソッドで返した画像に対応する深度を返します。
        (height, width / 2, 1)のuint16（ミリメートル）で、無効な画素は0です。
        """
        if self._returned_depth is None:
            raise RuntimeError(f"{self} has no depth for the last returned frame.")
        return self._returned_depth

    @check_if_not_connected
    def disconnect(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._zed.close()
        self._zed = None
