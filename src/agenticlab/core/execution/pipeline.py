"""Closed-loop pick and place: plan, act, check, and replan on failure."""

from __future__ import annotations

import logging
import time
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

from agenticlab.core.data_types import CheckResult, TaskPlan
from agenticlab.core.execution.action_wrapper import ActionWrapper
from agenticlab.core.hardware import BaseCamera
from agenticlab.core.perception.graspnet_wrapper import NoGraspError
from agenticlab.core.perception.obj_detector import ObjectDetector
from agenticlab.core.planning.action_checker import ActionChecker
from agenticlab.core.planning.grasp_planner import GraspPlanner
from agenticlab.core.planning.place_planner import PlacePlanner
from agenticlab.core.planning.task_parser import TaskParser
from agenticlab.utils.geometry_transforms import make_transform

logger = logging.getLogger(__name__)


class Pipeline:
    """Runs a task from one camera.

    A failed check, detection, or grasp is retried, then replanned. Robot, gripper,
    and LLM errors are raised, because they need a person.
    """

    def __init__(
        self,
        camera: BaseCamera,
        task_parser: TaskParser,
        obj_detector: ObjectDetector,
        grasp_planner: GraspPlanner,
        place_planner: PlacePlanner,
        action_checker: ActionChecker,
        action_wrapper: ActionWrapper,
        *,
        which_camera: str = "Kinect",
        max_replans: int = 5,
        max_retries: int = 2,
        settle_time: float = 5.0,
        enforce_checks: bool = True,
    ):
        """``enforce_checks=False`` only logs check results, for recorded images."""
        self.camera = camera
        self.task_parser = task_parser
        self.obj_detector = obj_detector
        self.grasp_planner = grasp_planner
        self.place_planner = place_planner
        self.action_checker = action_checker
        self.action_wrapper = action_wrapper
        self.which_camera = which_camera
        self.max_replans = max_replans
        self.max_retries = max_retries
        self.settle_time = settle_time
        self.enforce_checks = enforce_checks

    def run(self, task: str) -> bool:
        """Return whether the task was completed."""
        for attempt in range(1, self.max_replans + 1):
            logger.info("Attempt %d/%d: %s", attempt, self.max_replans, task)
            if attempt > 1:
                self._go_home()
            image, _, _ = self._capture()
            plan = self.task_parser.parse_task(task, image)
            self.task_parser.save_results(plan, image)
            logger.info("Plan: %s", plan.action_sequence)
            if self._execute(plan, task) and self._is_complete(plan, task):
                return True
        return False

    def _execute(self, plan: TaskPlan, task: str) -> bool:
        for index, action in enumerate(plan.action_sequence):
            info = plan.action_details[index] if plan.action_details else {}
            if not any(
                self._try_action(action, info, task) for _ in range(self.max_retries)
            ):
                logger.warning("Action failed: %s", action)
                return False
        return True

    def _try_action(self, action: str, info: Dict, task: str) -> bool:
        name, *objects = action.strip().strip("()").split()
        is_pick = name == "pick" and len(objects) >= 1
        if not is_pick and not (name.startswith("place") and len(objects) >= 2):
            logger.warning("Unsupported action: %s", action)
            return False

        image, depth, T_world_tcp = self._capture()
        precondition = info.get("precondition")
        if precondition and not self._passed(
            self.action_checker.check_precondition(image, action, precondition),
            "precondition",
            image,
            action,
        ):
            return False

        target = objects[0] if is_pick else objects[-1]
        detection = self.obj_detector.detect(image, target)
        if not detection.objects:
            logger.warning("%s not found", target)
            return False
        self.obj_detector.save_detection(image, detection)
        found = max(detection.objects, key=lambda obj: obj["score"])

        if is_pick:
            moved = self._pick(image, depth, T_world_tcp, found, target, action)
        else:
            moved = self._place(image, depth, T_world_tcp, found, target, task)
        if not moved:
            return False

        self._go_home()
        effect = info.get("effect")
        if not effect:
            return True
        image, _, _ = self._capture()
        result = self.action_checker.check_effect(image, action, effect)
        return self._passed(result, "effect", image, action)

    def _pick(self, image, depth, T_world_tcp, found, target, action) -> bool:
        try:
            grasp = self.grasp_planner.plan_grasp(
                color=image,
                depth=depth,
                obj_mask=found["bbox"],
                target_object=target,
                task_description=action,
                which_camera=self.which_camera,
                cur_eef_pose=T_world_tcp,
            )
        except NoGraspError as e:
            logger.warning("%s", e)
            return False
        self.grasp_planner.save_grasp_result(grasp)
        if (grasp.evaluation or {}).get("action") == "REJECT_GRASP":
            logger.warning("Grasp rejected: %s", grasp.evaluation)
            return False
        self.action_wrapper.pick(
            make_transform(grasp.rotation, grasp.translation), T_world_tcp
        )
        return True

    def _place(self, image, depth, T_world_tcp, found, target, task) -> bool:
        try:
            place = self.place_planner.plan_placing_point(
                image=image,
                depth=depth,
                initial_point=np.array(found["center_point"]),
                target_place=target,
                task_description=task,
                which_camera=self.which_camera,
            )
        except ValueError as e:  # outside the image, or no depth there
            logger.warning("No place point: %s", e)
            return False
        self.place_planner.save_results(
            image, place, self.place_planner.session_output_dir
        )
        if place.pose_3d is None:
            raise RuntimeError(f"No intrinsics for {self.which_camera}.")
        self.action_wrapper.place(
            make_transform(np.eye(3), place.pose_3d),
            frame="camera",
            T_world_tcp_current=T_world_tcp,
        )
        return True

    def _is_complete(self, plan: TaskPlan, task: str) -> bool:
        image, _, _ = self._capture()
        result = self.action_checker.check_task_completion(
            image, plan.goal_conditions or [task]
        )
        return self._passed(result, "task_completion", image, task)

    def _passed(
        self, result: CheckResult, kind: str, image: Image.Image, label: str
    ) -> bool:
        self.action_checker.save_result(result, kind, image, label)
        if not result.success:
            logger.warning("%s check failed: %s", kind, result.reasoning)
        return result.success or not self.enforce_checks

    def _capture(self) -> Tuple[Image.Image, np.ndarray, Optional[np.ndarray]]:
        """Return image, depth, and the TCP pose if the camera is on the wrist."""
        color, depth = self.camera.capture()
        on_wrist = self.which_camera == "RealSense"
        T_world_tcp = self.action_wrapper.get_eef_pose() if on_wrist else None
        return Image.fromarray(color), depth, T_world_tcp

    def _go_home(self) -> None:
        self.action_wrapper.move_to_home()
        time.sleep(self.settle_time)
