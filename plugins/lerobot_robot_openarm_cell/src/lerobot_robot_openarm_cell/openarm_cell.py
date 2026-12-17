import logging
import time
import math

from lerobot_robot_openarm import WAYPOINT_KEYS, OpenArm
from .config_openarm_cell import OpenArmCellConfig, LifterConfig
import openarm_can

logger = logging.getLogger(__name__)

# Pose of the arms (in the order of WAYPOINT_KEYS) in which the lifter can move without hitting anything
_LIFTER_SAFE_POSE = [0, 0, 0, 100, 0, 0, 0, 0] * 2
# Allowed error [deg] of the joints (except the grippers) from _LIFTER_SAFE_POSE before the lifter moves
_POSE_TOLERANCE = 10.0


class _PositionUnwrapper:
    """Unwrap an encoder position that wraps around within [-pmax, +pmax].

    Assumes the position changes by less than pmax between consecutive updates.
    """

    def __init__(self, pmax: float) -> None:
        self._pmax = pmax
        self._range = 2 * pmax
        self._prev_raw: float | None = None
        self.position = 0.0

    def update(self, raw: float) -> float:
        if self._prev_raw is None:
            self.position = raw
        else:
            delta = raw - self._prev_raw
            # wrap delta into [-pmax, +pmax)
            delta = (delta + self._pmax) % self._range - self._pmax
            self.position += delta
        self._prev_raw = raw
        return self.position

    def reset(self) -> None:
        """Forget the history so the next update starts from the raw value (e.g. after set_zero)."""
        self._prev_raw = None
        self.position = 0.0


class _Lifter:

    LEAD = 5 # mm
    STROKE = 300 # mm
    FEED_RATE = 60 # mm/s
    VELOCITY = FEED_RATE / LEAD * 2 * math.pi # rad/s
    PMAX = 12.5
    TIMEOUT = 60.0 # s

    def __init__(self, config: LifterConfig) -> None:
        self.lifter = openarm_can.OpenArm(config.port, config.use_can_fd)
        self.lifter.init_arm_motors(
            [openarm_can.MotorType.DM4310],
            [0x0A],
            [0x1A],
            [openarm_can.ControlMode.POS_VEL],
        )
        self._unwrapper = _PositionUnwrapper(self.PMAX)
        self._goal_height = 0.0

    def connect(self, calibrate: bool = True) -> None:
        self.lifter.enable_all()
        time.sleep(0.1)
        if calibrate:
            self.calibrate()

    def disconnect(self) -> None:
        self.lifter.disable_all()
        time.sleep(0.1)

    def calibrate(self) -> None:
        self.down()
        self.set_zero()
        time.sleep(0.1)

    def _refresh(self) -> openarm_can.Motor:
        self.lifter.refresh_all()
        self.lifter.recv_all()
        motor = self.lifter.get_arm().get_motors()[0]
        # Update on every read so that no wrap-around is missed
        self._unwrapper.update(motor.get_position())
        return motor

    @property
    def torque(self) -> float:
        return self._refresh().get_torque()

    @property
    def height(self) -> float:
        """Measured height [mm]."""
        self._refresh()
        return self._unwrapper.position * self.LEAD / (2 * math.pi)

    @property
    def goal_height(self) -> float:
        """Commanded height [mm]."""
        return self._goal_height

    @goal_height.setter
    def goal_height(self, value: float) -> None:
        # Commands from a policy are not limited, so keep the lifter off the mechanical ends
        self._goal_height = max(0.0, min(float(self.STROKE), value))
        if self._goal_height != value:
            logger.debug(f"Clipped lifter from {value:.2f} mm to {self._goal_height:.2f} mm")
        self.posvel_control(pos=self._goal_height / self.LEAD * 2 * math.pi, vel=self.VELOCITY)

    def posvel_control(self, pos: float, vel: float) -> None:
        param = openarm_can.PosVelParam()
        param.q = pos
        param.dq = vel
        self.lifter.get_arm().posvel_control_all([param])

    def up(self) -> None:
        self._move_until_stall(1000.0)

    def down(self) -> None:
        self._move_until_stall(-1000.0)

    def move_to(self, height: float) -> None:
        """Move to the height [mm] and wait until it is reached."""
        self.goal_height = height
        self._wait(lambda: abs(self.height - self.goal_height) < 1.0, f"reach {self.goal_height} mm")

    def _move_until_stall(self, pos: float) -> None:
        """Move slowly until the lifter stalls at the mechanical end."""
        self.posvel_control(pos=pos, vel=self.VELOCITY / 10)
        self._wait(lambda: abs(self.torque) >= 0.7, "reach the end")

    def _wait(self, done, goal: str) -> None:
        start = time.monotonic()
        try:
            while not done():
                # The full stroke takes STROKE / (FEED_RATE / 10) = 50 s even when homing, so the lifter is stuck
                if time.monotonic() - start > self.TIMEOUT:
                    raise TimeoutError(f"The lifter did not {goal} within {self.TIMEOUT} s.")
                time.sleep(0.01)
        except BaseException:
            self.disconnect()
            time.sleep(0.1)
            raise

    def set_zero(self) -> None:
        self.lifter.get_arm().set_zero_all()
        self._unwrapper.reset()
        self._goal_height = 0.0


class OpenArmCell(OpenArm):
    config_class = OpenArmCellConfig
    name = "openarm_cell"

    def __init__(self, config: OpenArmCellConfig) -> None:
        super().__init__(config)
        self._lifter = _Lifter(config.lifter_config)

    def disconnect(self) -> None:
        super().disconnect()
        self._lifter.disconnect()

    def _move_to_start(self) -> None:
        # Moving the lifter is safe only in this pose
        self._traverse([_LIFTER_SAFE_POSE])
        self._check_pose(_LIFTER_SAFE_POSE)
        # The height is counted from the zero set at the bottom, which is lost when the program restarts,
        # so the lifter always moves down to the bottom regardless of calibrate
        self._lifter.connect()
        self._lifter.move_to(self.config.lifter_config.initial_height)
        super()._move_to_start()

    def _move_to_end(self) -> None:
        self._traverse([*reversed(self.config.waypoints), _LIFTER_SAFE_POSE])

    def _check_pose(self, pose: list[float]) -> None:
        present = self._read_present_position()
        for key, target in zip(WAYPOINT_KEYS, pose):
            if not key.endswith("gripper.pos") and abs(present[key] - target) > _POSE_TOLERANCE:
                raise RuntimeError(
                    f"{key} is {present[key]:.1f} deg, not {target} deg. "
                    "The lifter does not move unless the arms are in the safe pose."
                )

    @property
    def observation_features(self) -> dict:
        features = super().observation_features
        features["lifter.pos"] = float
        return features

    def get_observation(self) -> dict:
        obs = super().get_observation()
        obs["lifter.pos"] = self._lifter.height
        return obs

    @property
    def action_features(self) -> dict:
        features = super().action_features
        features["lifter.pos"] = float
        return features

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        sent = super().send_action(action)
        if "lifter.pos" in action:
            self._lifter.goal_height = action["lifter.pos"]
            sent["lifter.pos"] = self._lifter.goal_height
        return sent
