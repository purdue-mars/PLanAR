"""Dynamixel gripper adapter."""

from __future__ import annotations

import logging
import time
from typing import Dict

import numpy as np

from agenticlab.core.hardware.base import BaseGripper
from agenticlab.core.hardware.dynamixel_client import DynamixelClient

logger = logging.getLogger(__name__)

SLIGHT_OPEN_DEG = 40.0
OVERCURRENT_MA = 500.0
OVERCURRENT_SECONDS = 1.0


class GripperController(BaseGripper):
    """Single-motor gripper. Connects and enables torque on construction.

    ``open`` and ``close`` return once the command is sent, not when the motion ends.
    """

    def __init__(self, config: Dict):
        self.config = config["gripper"]
        self.max_angle = self.config["max_angle"]
        self.min_angle = self.config["min_angle"]
        self.motors = [self.config["motor_id"]]
        self._overcurrent_start_time = None
        self.dxl_client = DynamixelClient(
            motor_ids=self.motors,
            port=self.config["port"],
            baudrate=self.config["baudrate"],
        )
        self.dxl_client.connect()
        self._configure_motor()

    def _configure_motor(self) -> None:
        pid = self.config["pid"]
        client = self.dxl_client
        client.set_torque_enabled(self.motors, False)
        client.sync_write(self.motors, [self.config["driven_mode"]], 11, 1)
        client.set_torque_enabled(self.motors, True)
        client.sync_write(self.motors, [pid["kp"]], 84, 2)
        client.sync_write(self.motors, [pid["ki"]], 82, 2)
        client.sync_write(self.motors, [pid["kd"]], 80, 2)
        # TODO: register 38 is EEPROM, which the motor locks while torque is on, so
        # this limit may never apply. Moving it changes grip force; test on hardware.
        client.sync_write(self.motors, [self.config["current_limit"]], 38, 2)

    def open(self, *, slight_open: bool = False) -> bool:
        angle = self.max_angle
        if slight_open:
            current_angle = np.rad2deg(self.dxl_client.read_pos()[0])
            angle = min(current_angle + SLIGHT_OPEN_DEG, self.max_angle)
        return self._move_to(angle)

    def close(self) -> bool:
        return self._move_to(self.min_angle)

    def _move_to(self, angle_deg: float) -> bool:
        self.dxl_client.set_torque_enabled(self.motors, True)
        if self._overcurrent():
            logger.warning("Sustained overcurrent; holding the current position.")
            self.dxl_client.write_desired_pos(self.motors, self.dxl_client.read_pos())
            return False
        self.dxl_client.write_desired_pos(self.motors, np.deg2rad([angle_deg]))
        return True

    def _overcurrent(self) -> bool:
        """Return whether current was also high at a command over a second ago."""
        if self.dxl_client.read_cur()[0] <= OVERCURRENT_MA:
            self._overcurrent_start_time = None
            return False
        if self._overcurrent_start_time is None:
            self._overcurrent_start_time = time.monotonic()
        return time.monotonic() - self._overcurrent_start_time >= OVERCURRENT_SECONDS

    def disconnect(self) -> None:
        self.dxl_client.disconnect()
