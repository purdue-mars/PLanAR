"""Local GraspNet (graspness) inference on an NVIDIA GPU.

Setup: docs/graspnet_installation.md. Heavy dependencies are imported on first use.
"""

from __future__ import annotations

import logging
import sys
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from agenticlab.core.paths import resolve_repo_path, third_party_path

logger = logging.getLogger(__name__)

GraspResult = Tuple[np.ndarray, np.ndarray, float, Optional[np.ndarray]]


class NoGraspError(RuntimeError):
    """This view gives no usable grasp; another picture might."""


def masked_points(depth: np.ndarray, mask: np.ndarray, camera_cfg: Dict) -> np.ndarray:
    """Back-project the masked depth pixels to camera-frame points in meters."""
    rows, cols = np.nonzero(mask)
    K = np.asarray(camera_cfg["intrinsic_matrix"], dtype=float)
    z = depth[rows, cols] / camera_cfg["factor_depth"]
    x = (cols - K[0, 2]) * z / K[0, 0]
    y = (rows - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], axis=1).astype(np.float32)


def select_grasp(
    scores: np.ndarray,
    rotations: np.ndarray,
    R_world_camera: np.ndarray,
    angle_range: Sequence[float],
) -> int:
    """Return the index of the best-scoring grasp approaching within ``angle_range``.

    The angle is 0 degrees for a straight-down approach and -180 for straight up.
    Raises NoGraspError if none is in range.
    """
    approach_z = (R_world_camera @ rotations)[:, 2, 0]
    angles = np.degrees(np.arccos(np.clip(approach_z, -1.0, 1.0))) - 180.0
    low, high = angle_range
    in_range = (low <= angles) & (angles <= high)
    if not in_range.any():
        raise NoGraspError(
            f"No grasp within [{low}, {high}] degrees of straight down; "
            f"the closest is {angles[np.argmin(np.abs(angles - (low + high) / 2))]:.0f}."
        )
    return int(np.argmax(np.where(in_range, scores, -np.inf)))


class GraspNetWrapper:
    """Keeps one checkpoint on the GPU and swaps it when the camera changes."""

    def __init__(self, config: Dict):
        self.cfg = config["Graspnet"]
        self.net = None
        self.loaded_camera = None

    def load(self, which_camera: str) -> None:
        """Load the checkpoint trained for ``which_camera``, if not already loaded."""
        if self.loaded_camera == which_camera:
            return
        root = third_party_path("graspness_unofficial")
        if not root.is_dir():
            raise RuntimeError(
                f"{root} not found. Follow docs/graspnet_installation.md."
            )
        # graspness is not a package; its modules import each other by bare name.
        for path in (root, root / "utils", root / "pointnet2", root / "dataset"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        try:
            import torch
            from models.graspnet import GraspNet
        except ImportError as e:
            raise ImportError(
                "GraspNet dependencies are missing. "
                "Follow docs/graspnet_installation.md."
            ) from e
        if not torch.cuda.is_available():
            raise RuntimeError(
                "GraspNet needs an NVIDIA GPU. To run it on another machine, "
                "see docs/graspnet_server.md."
            )

        checkpoint_path = resolve_repo_path(
            self.cfg[f"checkpoint_path_{which_camera.lower()}"], must_exist=True
        )
        self.net = self.loaded_camera = None  # free the old model first
        net = GraspNet(is_training=False)
        # weights_only=False can run code from the file: use trusted checkpoints only.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        net.load_state_dict(checkpoint["model_state_dict"])
        self.net = net.to("cuda:0").eval()
        self.loaded_camera = which_camera
        logger.info("Loaded %s for %s", checkpoint_path, which_camera)

    def predict(
        self,
        color: np.ndarray,
        depth: np.ndarray,
        workspace_mask: np.ndarray,
        camera_cfg: Dict,
        which_camera: str,
        *,
        cur_eef_pose: Optional[np.ndarray] = None,
        angle_range: Optional[Sequence[float]] = None,
        grasp_max_width: Optional[float] = None,
        render: bool = True,
        show_window: bool = False,
    ) -> GraspResult:
        """Return camera-frame ``(translation, rotation, width, image)``.

        ``cur_eef_pose`` is ``T_world_tcp``, required for the wrist RealSense.
        ``image`` is an RGB rendering of the grasp, or None if ``render`` is False.
        """
        R_world_camera = np.asarray(camera_cfg["handeye_calibration"]["rotation"])
        if which_camera == "RealSense":
            if cur_eef_pose is None:
                raise ValueError("cur_eef_pose is required for the wrist camera.")
            R_world_camera = np.asarray(cur_eef_pose)[:3, :3] @ R_world_camera
        if angle_range is None:
            angle_range = (-self.cfg["angle_threshold"], self.cfg["angle_threshold"])
        if grasp_max_width is None:
            grasp_max_width = self.cfg["grasp_max_width"]

        mask = (workspace_mask > 0) & (depth > 0)
        if not mask.any():
            raise NoGraspError("No valid depth inside the target region.")
        points = masked_points(depth, mask, camera_cfg)
        num_point = self.cfg["num_point"]
        if len(points) >= num_point:
            sample = np.random.choice(len(points), num_point, replace=False)
        else:
            extra = np.random.choice(len(points), num_point - len(points))
            sample = np.concatenate([np.arange(len(points)), extra])
        sampled = points[sample]

        self.load(which_camera)
        # Columns: score, width, height, depth, rotation (9), translation (3), id.
        grasps = self._infer(sampled)
        # The network itself never outputs more than 0.1 m.
        grasps[:, 1] = np.minimum(grasps[:, 1], grasp_max_width)
        if self.cfg["collision_thresh"] > 0:
            grasps = grasps[~self._collisions(grasps, sampled)]
        if len(grasps) == 0:
            raise NoGraspError("No collision-free grasp found.")

        # First 50 in network order, not score order, as in the paper experiments.
        grasps = grasps[:50]
        rotations = grasps[:, 4:13].reshape(-1, 3, 3)
        best = select_grasp(grasps[:, 0], rotations, R_world_camera, angle_range)
        image = None
        if render or show_window:
            image = self._render(
                grasps[best], points, color[mask] / 255.0, which_camera, show_window
            )
        translation = grasps[best, 13:16]
        if self.cfg["tcp_at_fingertips"]:
            translation = translation + grasps[best, 3] * rotations[best][:, 0]
        return translation, rotations[best], float(grasps[best, 1]), image

    def _infer(self, points: np.ndarray) -> np.ndarray:
        import torch
        from graspnet_dataset import minkowski_collate_fn
        from models.graspnet import pred_decode

        batch = minkowski_collate_fn(
            [
                {
                    "point_clouds": points,
                    "coors": points / self.cfg["voxel_size"],
                    "feats": np.ones_like(points),
                }
            ]
        )
        with torch.no_grad():
            end_points = self.net({k: v.to("cuda:0") for k, v in batch.items()})
            return pred_decode(end_points)[0].cpu().numpy()

    def _collisions(self, grasps: np.ndarray, points: np.ndarray) -> np.ndarray:
        from collision_detector import ModelFreeCollisionDetector
        from graspnetAPI import GraspGroup

        detector = ModelFreeCollisionDetector(
            points, voxel_size=self.cfg["voxel_size_cd"]
        )
        detector.finger_width = self.cfg["finger_width"]
        detector.finger_length = self.cfg["finger_length"]
        return detector.detect(
            GraspGroup(grasps),
            approach_dist=self.cfg["approach_dist"],
            collision_thresh=self.cfg["collision_thresh"],
        )

    @staticmethod
    def _render(
        grasp: np.ndarray,
        points: np.ndarray,
        colors: np.ndarray,
        which_camera: str,
        show_window: bool,
    ) -> np.ndarray:
        import open3d as o3d
        from graspnetAPI import GraspGroup

        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(points)
        cloud.colors = o3d.utility.Vector3dVector(colors)

        vis = o3d.visualization.Visualizer()
        if not vis.create_window("Grasp Visualization", visible=show_window):
            raise RuntimeError(
                "Open3D could not open a window. Without a display, use xvfb-run."
            )
        try:
            vis.add_geometry(cloud)
            for gripper in GraspGroup(grasp[None]).to_open3d_geometry_list():
                vis.add_geometry(gripper)
            view = vis.get_view_control()
            view.set_lookat(cloud.get_center())
            view.rotate(0, 2800.0 if which_camera == "RealSense" else 3141.59)
            vis.poll_events()
            vis.update_renderer()
            buffer = vis.capture_screen_float_buffer(do_render=True)
            image = (np.asarray(buffer) * 255).astype(np.uint8)
            if show_window:
                logger.info("Close the grasp window to continue")
                vis.run()
        finally:
            vis.destroy_window()

        rows, cols = np.nonzero(image.min(axis=2) <= 250)  # crop the white border
        if len(rows) == 0:
            return image
        return image[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
