"""UR5e robot-arm adapter over RTDE."""

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np

from agenticlab.core.hardware.base import BaseRobotArm
from agenticlab.utils.geometry_transforms import (
    pose6d_to_transform,
    transform_to_pose6d,
)

logger = logging.getLogger(__name__)


class RTDEController(BaseRobotArm):
    """Drive a UR5e, converting ``T_world_tcp`` to and from UR rotvec poses."""

    def __init__(self, config: Dict):
        self.config = config["UR5e"]
        self.ip_address = self.config["ip_address"]
        self.home_joints = list(self.config["home_joints"])
        limits = self.config["cartesian_limits_m"]
        self.cartesian_limits = np.array([limits[axis] for axis in "xyz"], dtype=float)
        self.rtde_c = None
        self.rtde_r = None
        self.is_connected = False

    def connect(self) -> bool:
        """Connect and set TCP/payload. Does not move the arm."""
        from rtde_control import RTDEControlInterface
        from rtde_receive import RTDEReceiveInterface

        try:
            self.rtde_c = RTDEControlInterface(self.ip_address)
            self.rtde_r = RTDEReceiveInterface(self.ip_address)
            self.rtde_c.setTcp(self.config["tcp_offset"])
            self.rtde_c.setPayload(
                self.config["payload_mass"], self.config["payload_cog"]
            )
        except Exception:
            logger.exception("Failed to connect to UR5e at %s", self.ip_address)
            self.disconnect()
            return False
        self.is_connected = True
        logger.info("Connected to UR5e at %s", self.ip_address)
        return True

    def disconnect(self) -> None:
        self.is_connected = False
        if self.rtde_c is not None:
            self.rtde_c.stopScript()
            self.rtde_c.disconnect()
            self.rtde_c = None
        if self.rtde_r is not None:
            self.rtde_r.disconnect()
            self.rtde_r = None

    def _require_connection(self) -> None:
        if not self.is_connected:
            raise ConnectionError("UR5e is not connected.")

    def move_pose(
        self,
        T_world_tcp: np.ndarray,
        *,
        speed: Optional[float] = None,
        acceleration: Optional[float] = None,
    ) -> bool:
        self._require_connection()
        pose = transform_to_pose6d(T_world_tcp)
        low, high = self.cartesian_limits.T
        if not np.all((low <= pose[:3]) & (pose[:3] <= high)):
            logger.error("Target TCP position %s is outside the limits.", pose[:3])
            return False
        return self.rtde_c.moveL(
            pose.tolist(),
            self.config["max_cartesian_speed"] if speed is None else speed,
            (
                self.config["max_cartesian_acceleration"]
                if acceleration is None
                else acceleration
            ),
        )

    def get_pose(self) -> np.ndarray:
        self._require_connection()
        return pose6d_to_transform(self.rtde_r.getActualTCPPose())

    def move_home(self) -> bool:
        self._require_connection()
        return self.rtde_c.moveJ(
            self.home_joints,
            self.config["max_joint_speed"],
            self.config["max_joint_acceleration"],
        )
