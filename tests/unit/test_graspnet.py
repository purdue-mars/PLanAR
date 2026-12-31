"""GraspNet tests with the network, collision check, and renderer faked; no GPU needed."""

import threading

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from agenticlab.core.paths import config_path
from agenticlab.core.perception import graspnet_wrapper
from agenticlab.core.perception.graspnet_http import GraspNetClient, make_server
from agenticlab.core.perception.graspnet_wrapper import (
    GraspNetWrapper,
    NoGraspError,
    masked_points,
    select_grasp,
)
from agenticlab.utils.geometry_transforms import pixel_to_camera_point

CAMERA = {
    "intrinsic_matrix": [[100.0, 0, 20.0], [0, 110.0, 15.0], [0, 0, 1]],
    "factor_depth": 1000.0,
    "handeye_calibration": {"rotation": np.eye(3).tolist()},
}
COLOR = np.zeros((30, 40, 3), dtype=np.uint8)
DEPTH = np.full((30, 40), 500, dtype=np.uint16)
MASK = np.ones((30, 40), dtype=bool)


def tilted(degrees):
    """Rotation whose approach (x) axis is ``degrees`` away from straight down."""
    return Rotation.from_euler("y", 90 - degrees, degrees=True).as_matrix()


def grasp_row(score, degrees, width=0.05):
    rotation = tilted(degrees).ravel()
    return np.concatenate([[score, width, 0.02, 0.02], rotation, [1, 2, 3], [-1]])


def test_masked_points_match_the_shared_projection():
    mask = np.zeros_like(MASK)
    mask[4, 7] = True
    expected = pixel_to_camera_point(
        [7, 4], DEPTH, CAMERA["intrinsic_matrix"], factor_depth=1000.0
    )
    np.testing.assert_allclose(masked_points(DEPTH, mask, CAMERA), [expected], 1e-6)


def test_select_grasp():
    rotations = np.stack([tilted(d) for d in (40, 10, 5)])
    scores = np.array([0.9, 0.8, 0.3])
    assert select_grasp(scores, rotations, np.eye(3), (-15, 15)) == 1
    with pytest.raises(NoGraspError, match="closest is -5"):
        select_grasp(scores, rotations, np.eye(3), (-2, 2))
    # Tilting the camera by 40 degrees makes the first grasp the vertical one.
    R_world_camera = Rotation.from_euler("y", 40, degrees=True).as_matrix()
    assert select_grasp(scores, rotations, R_world_camera, (-2, 2)) == 0


@pytest.fixture
def wrapper(monkeypatch):
    config = yaml.safe_load(config_path("graspnet_config.yaml").read_text())
    wrapper = GraspNetWrapper(config)
    grasps = np.stack([grasp_row(0.9, 0), grasp_row(0.8, 5, 0.1), grasp_row(0.7, 0)])
    monkeypatch.setattr(wrapper, "load", lambda which_camera: None)
    monkeypatch.setattr(wrapper, "_infer", lambda points: grasps.copy())
    monkeypatch.setattr(
        wrapper, "_collisions", lambda g, points: np.array([True, False, False])
    )
    monkeypatch.setattr(wrapper, "_render", lambda *args: COLOR)
    return wrapper


def test_predict_skips_collisions_and_limits_width(wrapper):
    translation, rotation, width, image = wrapper.predict(
        COLOR, DEPTH, MASK, CAMERA, "Kinect", render=False
    )
    np.testing.assert_allclose(translation, [1, 2, 3])
    np.testing.assert_allclose(rotation, tilted(5))
    assert width == 0.09
    assert image is None

    wrapper.cfg["tcp_at_fingertips"] = True  # moves along the approach axis
    deeper = wrapper.predict(COLOR, DEPTH, MASK, CAMERA, "Kinect", render=False)[0]
    np.testing.assert_allclose(deeper - translation, 0.02 * tilted(5)[:, 0])


def test_predict_errors(wrapper, monkeypatch):
    with pytest.raises(RuntimeError, match="No valid depth"):
        wrapper.predict(COLOR, DEPTH * 0, MASK, CAMERA, "Kinect")
    with pytest.raises(ValueError, match="cur_eef_pose"):
        wrapper.predict(COLOR, DEPTH, MASK, CAMERA, "RealSense")
    monkeypatch.setattr(wrapper, "_collisions", lambda g, p: np.ones(3, dtype=bool))
    with pytest.raises(RuntimeError, match="No collision-free grasp"):
        wrapper.predict(COLOR, DEPTH, MASK, CAMERA, "Kinect")


def test_missing_graspness_points_to_the_guide(monkeypatch, tmp_path):
    monkeypatch.setattr(
        graspnet_wrapper, "third_party_path", lambda name: tmp_path / name
    )
    with pytest.raises(RuntimeError, match="graspnet_installation.md"):
        GraspNetWrapper({"Graspnet": {}}).load("Kinect")


def test_http_round_trip_matches_local(wrapper):
    server = make_server(wrapper, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = GraspNetClient(f"http://127.0.0.1:{server.server_port}")
        args = (COLOR, DEPTH, MASK, CAMERA, "RealSense")
        kwargs = dict(cur_eef_pose=np.eye(4), angle_range=(-2, 2), grasp_max_width=0.04)
        local, remote = wrapper.predict(*args, **kwargs), client.predict(
            *args, **kwargs
        )
        for expected, actual in zip(local, remote):
            np.testing.assert_array_equal(actual, expected)
        assert client.predict(*args, **kwargs, render=False)[3] is None
        with pytest.raises(NoGraspError, match="No valid depth"):
            client.predict(COLOR, DEPTH * 0, MASK, CAMERA, "Kinect")
    finally:
        server.shutdown()
        server.server_close()
