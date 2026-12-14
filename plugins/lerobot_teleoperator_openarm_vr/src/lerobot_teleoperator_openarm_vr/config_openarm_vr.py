from dataclasses import dataclass

from lerobot.teleoperators import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("openarm_vr")
@dataclass
class OpenArmVRConfig(TeleoperatorConfig):
    # Port of the web server that the VR device connects to (https://<IP address of this PC>:<port>).
    port: int = 8080
    # Gripper position [deg] when the left trigger is released
    left_gripper_open: float = 45
    # Gripper position [deg] when the left trigger is fully pulled
    left_gripper_closed: float = -10
    # Gripper position [deg] when the right trigger is released
    right_gripper_open: float = -45
    # Gripper position [deg] when the right trigger is fully pulled
    right_gripper_closed: float = 10
