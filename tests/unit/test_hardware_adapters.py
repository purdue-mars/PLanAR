"""Adapter tests against fake SDK modules; no hardware needed."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

from agenticlab.core.hardware import gripper_controller
from agenticlab.core.hardware.gripper_controller import GripperController
from agenticlab.core.hardware.rtde_controller import RTDEController
from agenticlab.core.paths import config_path
from agenticlab.core.perception.camera.cam_capture import KinectCamera, RealSenseCamera
from agenticlab.utils.geometry_transforms import pose6d_to_transform

POSE = [0.3, -0.2, 0.4, 0.1, 0.2, 0.3]


def load_config(name):
    return yaml.safe_load(config_path(name).read_text())


@pytest.fixture
def arm(monkeypatch):
    control, receive = MagicMock(), MagicMock()
    receive.RTDEReceiveInterface.return_value.getActualTCPPose.return_value = POSE
    monkeypatch.setitem(sys.modules, "rtde_control", control)
    monkeypatch.setitem(sys.modules, "rtde_receive", receive)
    return RTDEController(load_config("ur5_config.yaml"))


def test_arm_connect_configures_without_moving(arm):
    assert arm.connect() is True
    arm.rtde_c.setTcp.assert_called_once_with([0, 0, 0.20, 0, 0, 0])
    arm.rtde_c.setPayload.assert_called_once_with(0.05, [0, 0, 0.05])
    arm.rtde_c.moveJ.assert_not_called()


def test_arm_converts_poses(arm):
    arm.connect()
    np.testing.assert_allclose(arm.get_pose(), pose6d_to_transform(POSE))
    arm.move_pose(pose6d_to_transform(POSE), speed=0.08)
    pose, speed, acceleration = arm.rtde_c.moveL.call_args.args
    np.testing.assert_allclose(pose, POSE)
    assert (speed, acceleration) == (0.08, 1.2)


@pytest.mark.parametrize("axis, value", [(0, 1.1), (1, -2.1), (2, -0.31)])
def test_arm_rejects_targets_outside_limits(arm, axis, value):
    arm.connect()
    target = pose6d_to_transform(POSE)
    target[axis, 3] = value
    assert arm.move_pose(target) is False
    arm.rtde_c.moveL.assert_not_called()


def test_arm_connection_failure(arm):
    sys.modules["rtde_receive"].RTDEReceiveInterface.side_effect = RuntimeError
    assert arm.connect() is False
    sys.modules[
        "rtde_control"
    ].RTDEControlInterface.return_value.disconnect.assert_called_once()
    with pytest.raises(ConnectionError):
        arm.move_home()


@pytest.fixture
def gripper(monkeypatch):
    client = MagicMock()
    client.read_pos.return_value = np.deg2rad([110.0])
    client.read_cur.return_value = np.array([0.0])
    monkeypatch.setattr(gripper_controller, "DynamixelClient", lambda **_: client)
    return GripperController(load_config("gripper_config.yaml"))


def commanded_degrees(gripper):
    return np.rad2deg(gripper.dxl_client.write_desired_pos.call_args.args[1])


def test_gripper_angles(gripper):
    for command, expected in [
        (gripper.open, 180.0),
        (gripper.close, 105.0),
        (lambda: gripper.open(slight_open=True), 150.0),
    ]:
        assert command() is True
        np.testing.assert_allclose(commanded_degrees(gripper), [expected])

    gripper.dxl_client.read_pos.return_value = np.deg2rad([170.0])
    gripper.open(slight_open=True)
    np.testing.assert_allclose(commanded_degrees(gripper), [180.0])


def test_gripper_holds_on_sustained_overcurrent(gripper, monkeypatch):
    clock = SimpleNamespace(monotonic=lambda: 10.0)
    monkeypatch.setattr(gripper_controller, "time", clock)
    gripper.dxl_client.read_cur.return_value = np.array([600.0])
    assert gripper.close() is True

    clock.monotonic = lambda: 11.5
    assert gripper.close() is False
    np.testing.assert_allclose(commanded_degrees(gripper), [110.0])

    gripper.dxl_client.read_cur.return_value = np.array([0.0])
    assert gripper.close() is True


def test_kinect_returns_rgb(monkeypatch):
    sdk = MagicMock()
    depth = np.ones((2, 2), dtype=np.uint16)
    sdk.PyK4A.return_value.get_capture.return_value = SimpleNamespace(
        color=np.full((2, 2, 4), [1, 2, 3, 255], dtype=np.uint8),
        transformed_depth=depth,
    )
    monkeypatch.setitem(sys.modules, "pyk4a", sdk)
    with KinectCamera() as camera:
        rgb, captured_depth = camera.capture()
    assert rgb.shape == (2, 2, 3)
    assert rgb[0, 0].tolist() == [3, 2, 1]
    np.testing.assert_array_equal(captured_depth, depth)
    sdk.PyK4A.return_value.stop.assert_called_once()


def test_realsense_returns_rgb_and_filtered_depth(monkeypatch):
    sdk = MagicMock()
    frames = sdk.align.return_value.process.return_value
    frames.get_color_frame.return_value.get_data.return_value = np.full(
        (2, 2, 3), [1, 2, 3], dtype=np.uint8
    )
    depth = np.ones((2, 2), dtype=np.uint16)
    # Both disparity transforms share this mock; the last filter's output is returned.
    sdk.disparity_transform.return_value.process.return_value.get_data.return_value = (
        depth
    )
    monkeypatch.setitem(sys.modules, "pyrealsense2", sdk)
    with RealSenseCamera() as camera:
        rgb, captured_depth = camera.capture()
        assert rgb[0, 0].tolist() == [3, 2, 1]
        np.testing.assert_array_equal(captured_depth, depth)
        frames.get_color_frame.return_value = None
        with pytest.raises(RuntimeError):
            camera.capture()
    sdk.pipeline.return_value.stop.assert_called_once()
