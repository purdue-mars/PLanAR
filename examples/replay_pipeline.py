"""Run the full pipeline on one recorded RGB-D frame with a mock robot.

    python examples/replay_pipeline.py --mock   # no GPU, no API key
    python examples/replay_pipeline.py          # real LLM and GraspNet

The picture never changes, so check results are logged but do not stop the run.
"""

import argparse
import json

import numpy as np
import yaml

from agenticlab.core.execution.action_wrapper import ActionWrapper
from agenticlab.core.execution.pipeline import Pipeline
from agenticlab.core.hardware import MockCamera, MockGripper, MockRobotArm
from agenticlab.core.llm import BaseLLMClient, LLMClientFactory
from agenticlab.core.paths import resolve_repo_path
from agenticlab.core.perception.obj_detector import ObjectDetector
from agenticlab.core.planning.action_checker import ActionChecker
from agenticlab.core.planning.grasp_planner import GraspPlanner
from agenticlab.core.planning.place_planner import PlacePlanner
from agenticlab.core.planning.task_parser import TaskParser

TASK = "Put the blue cup on the wooden block."

MOCK_PROBLEM = """(define (problem cup-on-block)
  (:domain vlmrobobench)
  (:objects blue-cup-1 wooden-block-1 table-1 - object)
  (:init (on-top-of blue-cup-1 table-1) (on-top-of wooden-block-1 table-1)
         (clear blue-cup-1) (clear wooden-block-1) (hand-empty))
  (:goal (and (on-top-of blue-cup-1 wooden-block-1)))
)
"""
MOCK_BOXES = {
    "blue-cup-1": [440, 540, 486, 600],
    "wooden-block-1": [438, 447, 524, 504],
}


class MockLLM(BaseLLMClient):
    """Canned replies for the default task and frame."""

    def __init__(self):
        super().__init__({"model": "mock"})

    def _build_messages(self, prompt, image=None):
        return [{"role": "user", "content": prompt}]

    def call(self, prompt, image=None, **kwargs):
        if "Given Domain File" in prompt:
            domain = resolve_repo_path("data/pddl/domains/stack_domain.pddl")
            return {
                "objects_identified": list(MOCK_BOXES),
                "updated_domain": domain.read_text(encoding="utf-8"),
                "problem_pddl": MOCK_PROBLEM,
                "action_sequence": [  # used if Fast Downward is not installed
                    "(pick blue-cup-1 table-1)",
                    "(place-on-object blue-cup-1 wooden-block-1)",
                ],
            }
        if "bounding_box" in prompt:
            return {
                "objects": [
                    {"label": name, "bounding_box": box}
                    for name, box in MOCK_BOXES.items()
                    if f"detect {name}." in prompt
                ]
            }
        if "grasp planning expert" in prompt:
            return {"action": "EXECUTE_GRASP"}
        return {"success": True, "reasoning": "mock"}


class MockGraspNet:
    """A straight-down grasp at the middle of the masked points."""

    def predict(self, color, depth, workspace_mask, camera_cfg, *args, **kwargs):
        from agenticlab.core.perception.graspnet_wrapper import masked_points

        points = masked_points(depth, workspace_mask & (depth > 0), camera_cfg)
        down_in_camera = -np.array(camera_cfg["handeye_calibration"]["rotation"])[2]
        side = np.cross(down_in_camera, [1.0, 0.0, 0.0])
        side /= np.linalg.norm(side)
        rotation = np.column_stack(
            [down_in_camera, side, np.cross(down_in_camera, side)]
        )
        return np.median(points, axis=0), rotation, 0.05, color


def load(path):
    return yaml.safe_load(resolve_repo_path(path).read_text(encoding="utf-8"))


def main(argv=None) -> bool:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mock", action="store_true", help="canned LLM and GraspNet")
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--color", default="examples/data/color.jpg")
    parser.add_argument("--depth", default="examples/data/depth.png")
    parser.add_argument("--camera", choices=["Kinect", "RealSense"], default="Kinect")
    parser.add_argument("--camera-config", default="configs/camera_config.yaml")
    parser.add_argument(
        "--tcp-pose",
        help="JSON file with the 4x4 T_world_tcp of the picture (needed for RealSense)",
    )
    args = parser.parse_args(argv)
    if args.camera == "RealSense" and not args.tcp_pose:
        parser.error("--camera RealSense needs --tcp-pose")

    pipeline_cfg = load("configs/pipeline.yaml")
    if args.mock:
        llm = MockLLM()
    else:
        llm_cfg = pipeline_cfg["llm"]
        provider = load("configs/llm_interface_config.yaml")["providers"][
            llm_cfg["provider"]
        ]
        llm = LLMClientFactory.create(
            llm_cfg["provider"], {**provider, "model": llm_cfg["model"]}
        )

    grasp_cfg = load("configs/grasp_planner_config.yaml")["GraspPlanner"]
    grasp_cfg.update(camera_cfg_path=args.camera_config, visualize_grasp=False)
    place_cfg = load("configs/place_planner_config.yaml")["PlacePlanner"]
    place_cfg["camera_cfg_path"] = args.camera_config
    grasp_planner = GraspPlanner(llm, grasp_cfg)
    if args.mock:
        grasp_planner._grasp_backend = MockGraspNet()

    home = np.eye(4)
    if args.tcp_pose:
        home = np.array(json.loads(resolve_repo_path(args.tcp_pose).read_text()))
    arm = MockRobotArm(home_pose=home)
    execution = {**pipeline_cfg["execution"], "which_camera": args.camera}
    execution["settle_time"] = 0.0
    pipeline = Pipeline(
        MockCamera.from_files(
            resolve_repo_path(args.color), resolve_repo_path(args.depth)
        ),
        TaskParser(llm),
        ObjectDetector(load("configs/obj_detector_config.yaml"), llm),
        grasp_planner,
        PlacePlanner(llm, place_cfg),
        ActionChecker(llm),
        ActionWrapper(
            arm,
            MockGripper(event_log=arm.commands),
            load("configs/action_wrapper.yaml"),
            load(args.camera_config),
        ),
        **execution,
        enforce_checks=False,
    )
    done = pipeline.run(args.task)
    for command in arm.commands:
        pose = command.get("T_world_tcp")
        where = "" if pose is None else f" to {np.round(pose[:3, 3], 3)}"
        print(f"{command['device']}: {command['action']}{where}")
    print("All actions ran." if done else "FAILED: see the warnings above.")
    return done


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
