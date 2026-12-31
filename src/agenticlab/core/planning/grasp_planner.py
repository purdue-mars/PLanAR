"""Grasp planning: GraspNet candidate generation + optional VLM evaluation.

GraspNet runs on the local GPU by default, or on a remote server if
``graspnet_server_url`` is set. It is loaded on first use, so this module can be
imported without the heavy perception stack installed.
"""

import json
import logging
import os
import time
from datetime import datetime
from typing import Dict, Optional, Sequence

import numpy as np
import yaml
from PIL import Image

from agenticlab.core.data_types import GraspPose
from agenticlab.core.llm import BaseLLMClient
from agenticlab.core.paths import output_path, resolve_repo_path

logger = logging.getLogger(__name__)


def mask_from_bbox(bbox: Sequence[float], shape, margin: int = 10) -> np.ndarray:
    """Return a boolean mask of ``[x1, y1, x2, y2]`` grown by ``margin`` pixels."""
    x1, y1, x2, y2 = (int(value) for value in bbox)
    mask = np.zeros(shape, dtype=bool)
    mask[
        max(0, y1 - margin) : max(0, y2 + margin + 1),
        max(0, x1 - margin) : max(0, x2 + margin + 1),
    ] = True
    return mask


class GraspPlanner:
    """Plans grasp poses with GraspNet and evaluates them with a VLM."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        cfg: Optional[Dict] = None,
        cfg_path: Optional[os.PathLike] = None,
    ):
        """
        Args:
            llm_client: Injected LLM client (use a mock client in tests).
            cfg: Dict config (either full YAML or GraspPlanner section).
            cfg_path: Optional path to YAML config. If cfg is None, defaults to
                repo_root/configs/grasp_planner_config.yaml
        """
        self.llm_client = llm_client
        raw_cfg = cfg if cfg is not None else self._load_default_cfg(cfg_path)
        self.cfg = raw_cfg.get("GraspPlanner", raw_cfg)

        self.use_evaluation = self.cfg.get("use_vlm_for_grasp_evaluation", True)

        # Evaluation prompt: inline config takes precedence over file path
        if "evaluation_prompt" in self.cfg:
            self.evaluation_prompt_template = self.cfg["evaluation_prompt"]
        else:
            prompt_file = resolve_repo_path(
                self.cfg.get(
                    "evaluation_prompt_path",
                    "configs/prompts/grasp_pose_evaluation_prompt.txt",
                ),
                must_exist=False,
            )
            if prompt_file.exists():
                self.evaluation_prompt_template = prompt_file.read_text(
                    encoding="utf-8"
                )
            else:
                logger.warning(
                    "Evaluation prompt not found (%s); using empty prompt.",
                    prompt_file,
                )
                self.evaluation_prompt_template = ""

        # GraspNet / camera configs (optional until the backend is used)
        self.graspnet_cfg = self._load_optional_yaml(
            self.cfg.get("graspnet_cfg_path", "configs/graspnet_config.yaml")
        )
        self.camera_cfg = self._load_optional_yaml(
            self.cfg.get("camera_cfg_path", "configs/camera_config.yaml")
        )

        self._grasp_backend = None

        base_output_dir = self.cfg.get("output_dir", "output/grasp_planner")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_output_dir = str(
            output_path(os.path.join(base_output_dir, timestamp))
        )

        logger.info("GraspPlanner initialized.")

    @classmethod
    def _load_default_cfg(cls, cfg_path: Optional[os.PathLike]) -> Dict:
        if cfg_path is None:
            cfg_path = "configs/grasp_planner_config.yaml"
        cfg_file = resolve_repo_path(cfg_path, must_exist=True)
        with cfg_file.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    @staticmethod
    def _load_optional_yaml(path: os.PathLike) -> Optional[Dict]:
        fp = resolve_repo_path(path, must_exist=False)
        if not fp.exists():
            logger.debug("Optional config not found: %s", fp)
            return None
        with fp.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def plan_grasp(
        self,
        color: Image.Image,
        depth: np.ndarray,
        obj_mask: np.ndarray,
        target_object: str,
        task_description: str,
        which_camera: str = "Kinect",  # Options: "Kinect", "RealSense"
        cur_eef_pose=None,
        angle_range=None,
        grasp_max_width=None,
    ) -> GraspPose:
        """Generate a grasp candidate and (optionally) evaluate it with a VLM."""
        logger.info("Generating grasp candidate with %s...", which_camera)
        grasp_pose = self._generate_grasp_candidate(
            np.array(color)[:, :, :3],
            depth,
            obj_mask,
            which_camera,
            cur_eef_pose=cur_eef_pose,
            angle_range=angle_range,
            grasp_max_width=grasp_max_width,
        )
        if self.use_evaluation:
            logger.info("Evaluating grasp candidate with VLM...")
            grasp_pose.evaluation = self.evaluate_grasp(
                grasp_image_path=grasp_pose.visualization_path,
                target_object=target_object,
                task_description=task_description,
            )
        return grasp_pose

    def _get_grasp_backend(self):
        """Create the GraspNet backend on first use, then keep it loaded."""
        if self._grasp_backend is None:
            server_url = self.cfg.get("graspnet_server_url")
            if server_url:
                from agenticlab.core.perception.graspnet_http import GraspNetClient

                self._grasp_backend = GraspNetClient(server_url)
            else:
                from agenticlab.core.perception.graspnet_wrapper import GraspNetWrapper

                if self.graspnet_cfg is None:
                    raise RuntimeError("graspnet_cfg_path does not exist.")
                self._grasp_backend = GraspNetWrapper(self.graspnet_cfg)
        return self._grasp_backend

    def _generate_grasp_candidate(
        self,
        color: np.ndarray,
        depth: np.ndarray,
        obj_mask: np.ndarray,
        which_camera: str,
        cur_eef_pose=None,
        angle_range=None,
        grasp_max_width=None,
    ) -> GraspPose:
        """Use GraspNet to generate a grasp candidate."""
        if self.camera_cfg is None:
            raise RuntimeError("camera_cfg_path does not exist.")
        show_window = self.cfg.get("visualize_grasp", True)
        translation, rotation, width, image = self._get_grasp_backend().predict(
            color,
            depth,
            mask_from_bbox(obj_mask, depth.shape),
            self.camera_cfg[which_camera],
            which_camera,
            cur_eef_pose=cur_eef_pose,
            angle_range=angle_range,
            grasp_max_width=grasp_max_width,
            render=self.use_evaluation or show_window,
            show_window=show_window,
        )
        visualization_path = None
        if image is not None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            visualization_path = os.path.join(
                self.session_output_dir, f"grasp_viz_{timestamp}.png"
            )
            Image.fromarray(image).save(visualization_path)
        return GraspPose(
            translation=translation.tolist(),
            rotation=rotation.tolist(),
            width=width,
            visualization_path=visualization_path,
        )

    def evaluate_grasp(
        self,
        grasp_image_path: str,
        target_object: str,
        task_description: str,
    ) -> Dict:
        """Use the VLM to evaluate the grasp pose from its visualization image."""
        grasp_image = Image.open(grasp_image_path)

        prompt = self.evaluation_prompt_template.format(
            target_object=target_object,
            task_description=task_description,
        )

        start_time = time.time()
        result = self.llm_client.call(prompt=prompt, image=grasp_image)
        result["elapsed_time"] = time.time() - start_time
        return result

    def save_grasp_result(self, grasp_pose: GraspPose):
        result = {
            "timestamp": datetime.now().isoformat(),
            "grasp_pose": grasp_pose.to_dict() if grasp_pose else None,
        }
        result_path = os.path.join(
            self.session_output_dir, "grasp_planning_result.json"
        )
        with open(result_path, "w") as f:
            json.dump(result, f, indent=4, ensure_ascii=False)
        logger.info("Grasp planning result saved to %s", result_path)
