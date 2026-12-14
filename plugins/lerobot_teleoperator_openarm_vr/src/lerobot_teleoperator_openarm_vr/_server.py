import asyncio
import json
import os
import ssl
import time
import socket
from pathlib import Path
from threading import Event, Lock, Thread
from typing import TypedDict

import aiortc.codecs.h264
import aiortc.codecs.vpx
import cv2
import numpy as np
import placo
from aiohttp import web
from aiortc import (
    RTCConfiguration,
    RTCDataChannel,
    RTCPeerConnection,
    RTCSessionDescription,
    VideoStreamTrack,
)
from av import VideoFrame
from scipy.spatial.transform import Rotation as R

_ROOT = Path(__file__).parent


def _local_address() -> str | None:
    """
    デフォルトルートで使うPCのIPv4アドレスです。デフォルトルートがなければNoneを返します。
    """
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            # No packet is sent; connect() only looks up the route
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        except OSError:
            return None

# aiortc caps the bitrate at 1.5 Mbps (VP8) / 3 Mbps (H264), which is too low for stereo video
for _codec in (aiortc.codecs.vpx, aiortc.codecs.h264):
    _codec.DEFAULT_BITRATE = 10_000_000
    _codec.MAX_BITRATE = 20_000_000


class ControllerAxes(TypedDict):
    """
    thumbstick/touchpadの傾きです。それぞれ-1〜1の範囲を取ります。
    """

    x: float
    """
    左が負、右が正です。
    """
    y: float
    """
    上(奥)が負、下(手前)が正です。
    """


class ControllerComponent(TypedDict):
    """
    ControllerComponentは、VRコントローラーの各コンポーネントの状態を表すための型情報を提供します。

    以下のように辞書として使用されます:

    >>> component: ControllerComponent = {
    ...     "id": "xr-standard-trigger",
    ...     "type": "trigger",
    ...     "value": 0.5
    ... }
    >>> component["id"]
    'xr-standard-trigger'
    """

    id: str
    """
    idは、VRコントローラーのコンポーネントを識別するための文字列です。例として、
    [Oculus Quest 2のコントローラのコンポーネント](https://doc.babylonjs.com/img/how_to/xr/xr-quest2-controllers_ids_mapping.jpg)
    を確認してください。
    """
    type: str
    """
    typeは、VRコントローラーのコンポーネントの種類を表す文字列です。 以下のいずれかの値を取ります:
    
    - "trigger"
    - "squeeze"
    - "touchpad"
    - "thumbstick"
    - "button"
    """
    value: float
    """
    コンポーネントの状態を表す数値です。
    """
    axes: ControllerAxes
    """
    thumbstick/touchpadの傾きです。それ以外のコンポーネントでは常に0です。
    """


class ControllerState(TypedDict):
    """
    ControllerStateは、VRコントローラーの状態を表すための型情報を提供します。
    """

    profileId: str
    """
    コントローラのプロファイルIDを表す文字列です。例えば、Oculus Quest 2のコントローラの場合は "oculus-touch" などが入ります。
    """
    position: list[float]
    """
    コントローラの位置を表します。[x, y, z]の形式で保存されます。
    """
    quaternion: list[float]
    """
    コントローラの回転をクォータニオン形式で表します。[x, y, z, w]の形式で保存されます。
    """
    components: dict[str, ControllerComponent]
    """
    コントローラの各コンポーネントの状態を表す辞書です。キーはコンポーネントのidで、値はControllerComponent型の辞書です。
    キーの例は、ControllerComponentのidの説明を参照してください。
    """


class VROpenArmRetargeter:
    """
    VROpenArmRetargeterは、VRコントローラーの動きをOpenArmの関節角度に変換するためのクラスです。
    """

    def __init__(self):
        self._robot = placo.RobotWrapper(str(_ROOT / "openarm_v20_minimal.urdf"))
        self._solver = placo.KinematicsSolver(self._robot)
        self._solver.mask_fbase(True)
        # self._solver.enable_velocity_limits(True)
        self._solver.dt = 0.033
        self._left_hand_task = self._solver.add_frame_task("openarm_left_ee_base_link", np.eye(4))
        self._left_hand_task.configure("openarm_left_ee_base_link", "soft", 1.0, 1.0)
        self._right_hand_task = self._solver.add_frame_task("openarm_right_ee_base_link", np.eye(4))
        self._right_hand_task.configure("openarm_right_ee_base_link", "soft", 1.0, 1.0)
        self._left_manip_task = self._solver.add_manipulability_task(
            "openarm_left_ee_base_link", "both", 1.0
        )
        self._left_manip_task.configure("manipulability", "soft", 1e-3)
        self._right_manip_task = self._solver.add_manipulability_task(
            "openarm_right_ee_base_link", "both", 1.0
        )
        self._right_manip_task.configure("manipulability", "soft", 1e-3)
        # import placo_utils
        # viz = placo_utils.visualization.robot_viz(self._robot)

    def retarget(
        self,
        motion: dict[str, ControllerState],
        current_goal_position: list[float],
        velocity_limit: list[float] | float | None = 0.3,
    ) -> list[float] | None:
        """
        VRコントローラーの動きをOpenArmの関節角度に変換します。motionはVRコントローラの状態を表す辞書で、
        キーは"leftController"、"rightController"、"headMountedDisplay"を含みます。
        通常は、VRAppliationのmotionプロパティを渡します。current_goal_positionはOpenArmの現在の目標位置のリストです。
        腕の関節角度だけを求め、グリッパーの角度はcurrent_goal_positionの値のままにします。
        velocity_limitは、各関節速度の制限値です。デフォルトで関節速度制限が有効化されています。
        Noneを渡すと速度制限を無効化します。
        逆運動学が解けないとき（コントローラーの姿勢が不正なときなど）はNoneを返します。
        """
        try:
            left_quat = motion["leftController"]["quaternion"]
            left_pos = motion["leftController"]["position"]
            right_quat = motion["rightController"]["quaternion"]
            right_pos = motion["rightController"]["position"]
            head_quat = motion["headMountedDisplay"]["quaternion"]
            head_pos = motion["headMountedDisplay"]["position"]

            # Convert values into the robot coordinate system
            left_rot = self._convert_quaternion_to_rotation(left_quat)
            right_rot = self._convert_quaternion_to_rotation(right_quat)
            head_rot = self._convert_quaternion_to_rotation(head_quat)
            left_pos = self._calculate_hand_position(left_pos, head_pos, head_rot)
            right_pos = self._calculate_hand_position(right_pos, head_pos, head_rot)

            # Adjust position to sync with robot hands
            left_pos[0] -= 0.2
            left_pos[2] += 0.3
            right_pos[0] -= 0.2
            right_pos[2] += 0.3

            # Adjust rotation to sync with robot hands
            left_rot *= R.from_euler("xyz", [0, -np.pi / 2.0, 0])
            right_rot *= R.from_euler("xyz", [0, -np.pi / 2.0, 0])
            left_rot = left_rot.as_matrix()
            right_rot = right_rot.as_matrix()
            rpy = head_rot.as_euler("xyz")
            idx_to_placo = [0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15]
            self._robot.state.q[7:] = np.array(current_goal_position)[idx_to_placo]
            self._robot.update_kinematics()
            self._left_hand_task.position().target_world = left_pos
            self._left_hand_task.orientation().R_world_frame = left_rot
            self._right_hand_task.position().target_world = right_pos
            self._right_hand_task.orientation().R_world_frame = right_rot
            self._solver.solve(True)
            idx_to_joint = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16]
            joints = self._robot.state.q[7:][idx_to_joint]
            # The grippers are not part of the retargeting
            joints[7] = current_goal_position[7]
            joints[15] = current_goal_position[15]
            if velocity_limit:
                target = np.array(joints)
                current = np.array(current_goal_position)
                if isinstance(velocity_limit, (int, float)):
                    velocity_limit = [velocity_limit] * 16
                velocity_limit = np.array(velocity_limit)
                joints = self._limit_velocity(current, target, velocity_limit)
            if not np.all(np.isfinite(joints)):
                raise ValueError("the solution is not finite")
            return joints
        except Exception as e:
            print("IK error:", e)
            return None

    # Convert babylon coordinate system to robot coordinate system
    # Babylon coordinate system is right-handed system, but robot coordinate system is left-handed system,
    # so we need to invert x and y axis
    # quat = [x, y, z, w] in babylon coordinate system
    @staticmethod
    def _convert_quaternion_to_rotation(quat):
        quat = [-quat[0], -quat[1], quat[2], quat[3]]
        rot_robot_to_babylon = R.from_euler("xyz", [np.pi / 2.0, 0, -np.pi / 2.0])
        rot_babylon_to_controller = R.from_quat(quat)
        rot_controller_to_robot = R.from_euler("xyz", [-np.pi / 2.0, np.pi / 2.0, 0])
        rot_robot = (
            rot_robot_to_babylon * rot_babylon_to_controller * rot_controller_to_robot
        )
        return rot_robot

    # Convert controller positions to robot coordinate system
    @staticmethod
    def _convert_position(pos):
        return np.array([pos[2], -pos[0], pos[1]])

    # Calculate hand position relative to virtual robot base calculated from head position
    # inputs are positions in babylon coordinate system
    @staticmethod
    def _calculate_hand_position(controller_pos, head_pos, head_rot):
        controller_pos_robot = VROpenArmRetargeter._convert_position(controller_pos)
        head_pos_robot = VROpenArmRetargeter._convert_position(head_pos)
        head_to_neck = -head_rot.apply([0.0808, 0, 0.091])
        neck_to_base = -np.array([0.0808, 0, 0.525])
        virtual_robot_base_pos = head_pos_robot + head_to_neck + neck_to_base
        hand_pos = controller_pos_robot - virtual_robot_base_pos
        return hand_pos

    def _limit_velocity(
        self, current: np.ndarray, target: np.ndarray, velocity_limit: np.ndarray
    ):
        delta = target - current
        max_delta = velocity_limit * self._solver.dt
        index = np.abs(delta) > max_delta
        delta[index] = np.sign(delta[index]) * max_delta[index]
        return current + delta


class StereoCameraStreamTrack(VideoStreamTrack):
    """
    サイドバイサイド形式のステレオカメラ映像をストリーミングするクラスです。
    """

    def __init__(
        self,
        device: str | int | None = None,
        size: tuple[int, int] | None = None,
        codec: str = "MJPG",
    ):
        """
        deviceはステレオカメラのデバイス名またはデバイス番号を設定します。Noneを設定するとデバイスに接続せず、
        frameプロパティに設定されたフレーム（RGB）を配信します。最初のフレームが設定されるまでは配信を待機します。
        sizeとcodecはデバイスに接続する場合のみ使用し、それぞれフレームの縦横のピクセル数とビデオコーデックです。
        """
        super().__init__()
        self._frame = None
        self._lock = Lock()
        if device:
            height, width = size
            self.capture = cv2.VideoCapture(device)
            self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*codec))
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.stop_event = Event()
            self.thread = Thread(target=self._read)
            self.thread.start()
            for _ in range(10):
                with self._lock:
                    if self._frame is not None:
                        return
                time.sleep(0.1)
            with self._lock:
                self._frame = np.zeros((height, width, 3), dtype=np.uint8)
        else:
            self.capture = None

    def _read(self):
        while not self.stop_event.is_set():
            success, image = self.capture.read()
            if not success:
                print("Could not read frame from camera")
            else:
                with self._lock:
                    self._frame = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    @property
    def frame(self):
        """
        ステレオカメラのフレーム（RGB）を取得します。デバイスに接続しない場合は、配信するフレームを設定します。
        """
        with self._lock:
            return self._frame

    @frame.setter
    def frame(self, value):
        with self._lock:
            self._frame = value

    async def recv(self):
        """
        @private
        """
        while self.frame is None:
            await asyncio.sleep(0.1)
        pts, time_base = await self.next_timestamp()
        with self._lock:
            frame = self._frame
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2YUV_I420)
        frame = VideoFrame.from_ndarray(frame, format="yuv420p")
        frame.pts = pts
        frame.time_base = time_base
        return frame

    def stop(self) -> None:
        """
        ステレオカメラ映像のストリーミングを停止します。終了時に必ず実行する必要があります。VRApplicationに渡した場合は、
        VRApplicationの終了時に実行されます。
        """
        super().stop()
        if self.capture:
            self.stop_event.set()
            self.thread.join()
            self.capture.release()


class VRApplication:
    """
    VRアプリケーションを配信するクラスです。配信されたアプリケーションは、VRデバイス内で実行されます。
    アプリケーションを取得するには、VRデバイスのウェブブラウザでhttps://IP:ポート番号にアクセスします。IPは、
    このクラスを動作させているPCのIPです。VRデバイス内で実行されるWebXR
    アプリケーションと通信し、映像のストリーミングとコントローラ情報の取得を行います。
    """

    def __init__(self, stream: VideoStreamTrack = VideoStreamTrack(), port: int = 8080):
        """
        streamはサイドバイサイド形式のストリームトラックです。StereoCameraStreamTrackを使用できます。
        独自のビデオストリームを使用する場合は、VideoStreamTrackを継承してrecv()をオーバーライドします。
        portはアプリケーションを配信するポート番号です。

        オブジェクト作成後、run_app()でアプリケーションの配信を開始します。

        >>> stream = StereoCameraStreamTrack("/dev/stereocamera", (720, 2560), "YUYV")
        >>> app = VRApplication(stream)
        >>> app.run_app()
        >>> app.stop()
        """
        self._app = web.Application()
        self._pc = None
        self._channel = None
        self._flag = False
        self._motion = None
        self._lock = Lock()
        self._stream = stream
        self._port = port
        self._camera_info = None

    @property
    def camera_info(self) -> dict | None:
        """
        VRアプリケーションに送るカメラ情報です。片目の画像サイズ"width"、"height"、内部パラメータ"fx"、"fy"、"cx"、"cy"
        （ピクセル）を設定します。変更すると接続中のアプリケーションに送信されます。
        """
        return self._camera_info

    @camera_info.setter
    def camera_info(self, value: dict) -> None:
        if value == self._camera_info:
            return
        self._camera_info = value
        if hasattr(self, "_loop"):
            self._loop.call_soon_threadsafe(self._send_camera_info)

    def _send_camera_info(self):
        if self._channel and self._channel.readyState == "open" and self._camera_info:
            self._channel.send(json.dumps({"camera": self._camera_info}))

    @property
    def motion(self) -> dict[str, ControllerState]:
        """
        VRコントローラの情報を取得します。キーは、"leftController"、"rightController"、
        "headMountedDisplay"を含み、値はControllerStateです。

        例えば、以下のようにして右コントローラのAボタンの状態を取得できます。

        ```
        motion["rightController"]["components"]["a-button"]["value"]
        ```
        """
        with self._lock:
            return self._motion

    async def _offer(self, request):
        if self._pc:
            await self._pc.close()
        self._pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self._pc.addTrack(self._stream)
        self._pc.add_listener("datachannel", self._on_datachannel)
        params = await request.json()
        offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])
        await self._pc.setRemoteDescription(offer)
        answer = await self._pc.createAnswer()
        await self._pc.setLocalDescription(answer)
        return web.Response(
            content_type="application/json",
            text=json.dumps(
                {
                    "sdp": self._pc.localDescription.sdp,
                    "type": self._pc.localDescription.type,
                }
            ),
        )

    def _on_datachannel(self, ch: RTCDataChannel):
        self._channel = ch
        self._channel.add_listener("message", self._on_message)
        self._send_camera_info()

    def _on_message(self, message):
        if self._flag:
            self._flag = False
            return
        else:
            self._flag = True
        try:
            with self._lock:
                self._motion = json.loads(message)
        except Exception:
            print("Invalid message:", message)
            return

    async def _shutdown(self, app):
        if self._pc:
            await self._pc.close()
        self._stream.stop()

    async def _index(self, request):
        content = open(_ROOT / "index.html", "r", encoding="utf-8").read()
        return web.Response(content_type="text/html", text=content)

    """
    async def babylon(self, request):
        content = open(_ROOT / "babylon.js", "r").read()
        return web.Response(content_type="text/javascript", text=content)
    """

    def run_app(self):
        """
        VRアプリケーションの配信を開始します。
        """
        cert = _ROOT / "cert.pem"
        key = _ROOT / "key.pem"
        if not cert.exists() or not key.exists():
            os.system(
                f"openssl req -x509 -newkey rsa:2048 -keyout {key} -out {cert} -days 365 -nodes -batch"
            )
        ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_context.load_cert_chain(cert, key)
        self._app.on_shutdown.append(self._shutdown)
        self._app.router.add_get("/", self._index)
        self._app.router.add_post("/offer", self._offer)

        # self.app.router.add_get("/babylon.js", self.babylon)
        # self.app.router.add_static("/profiles", _ROOT / "profiles")
        # Start aiohttp in a separate thread with its own event loop.
        started = Event()
        errors = []

        def _run():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            self._runner = web.AppRunner(self._app)
            loop.run_until_complete(self._runner.setup())
            site = web.TCPSite(self._runner, "0.0.0.0", self._port, ssl_context=ssl_context)
            try:
                loop.run_until_complete(site.start())
            except OSError as e:
                # e.g. the port is in use. Report it to run_app() instead of failing silently in this thread
                errors.append(e)
                loop.run_until_complete(self._runner.cleanup())
                return
            finally:
                started.set()
            try:
                loop.run_forever()
            finally:
                loop.run_until_complete(self._runner.cleanup())

        self.thread = Thread(target=_run, daemon=True)
        self.thread.start()
        started.wait()
        if errors:
            raise OSError(
                f"Cannot start the VR server on port {self._port}: {errors[0]}. "
                "If another program uses the port, choose another one with --teleop.port."
            ) from errors[0]

        address = _local_address()
        hosts = [address] if address else []
        if Path("/run/avahi-daemon/socket").exists():
            # avahi-daemon publishes <hostname>.local, which stays the same when the IP address changes
            hosts.append(f"{socket.gethostname()}.local")
        urls = " or ".join(f"https://{host}:{self._port}" for host in hosts or ["<IP address of this PC>"])
        print(f"Please access {urls} from the web browser on your VR device.")

    def stop(self):
        """
        VRアプリケーションを停止します。この関数は終了時に必ず実行する必要が有ります。
        """
        # Stop the aiohttp server running in the separate thread/loop
        if hasattr(self, "_loop") and self._loop.is_running():
            loop = self._loop

            async def _shutdown_runner():
                try:
                    await self._runner.cleanup()
                except Exception:
                    pass

            fut = asyncio.run_coroutine_threadsafe(_shutdown_runner(), loop)
            try:
                fut.result(timeout=5)
            except Exception:
                pass
            loop.call_soon_threadsafe(loop.stop)
            self.thread.join(timeout=5)
