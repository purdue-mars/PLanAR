"""Pipeline control flow with every module faked, plus the offline example."""

import runpy
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from agenticlab.core.data_types import GraspPose, PlacingPoint
from agenticlab.core.execution.pipeline import Pipeline
from agenticlab.core.hardware import MockCamera
from agenticlab.core.paths import repo_root
from agenticlab.core.perception.graspnet_wrapper import NoGraspError

PICK, PLACE = "(pick cup table)", "(place-on-object cup plate)"
OK, BAD = SimpleNamespace(success=True), SimpleNamespace(success=False, reasoning="no")


def make_pipeline(actions=(PICK, PLACE), **options):
    m = {
        name: MagicMock()
        for name in (
            "task_parser",
            "obj_detector",
            "grasp_planner",
            "place_planner",
            "action_checker",
            "action_wrapper",
        )
    }
    m["task_parser"].parse_task.return_value = SimpleNamespace(
        action_sequence=list(actions),
        action_details=[{"precondition": "p", "effect": "e"} for _ in actions],
        goal_conditions=["g"],
    )
    m["obj_detector"].detect.return_value = SimpleNamespace(
        objects=[{"bbox": [0, 0, 2, 2], "center_point": [1, 1], "score": 1.0}]
    )
    m["grasp_planner"].plan_grasp.return_value = GraspPose(
        [0, 0, 1], np.eye(3).tolist(), 0.05
    )
    m["place_planner"].plan_placing_point.return_value = PlacingPoint([1, 1], [0, 0, 1])
    for check in ("precondition", "effect", "task_completion"):
        getattr(m["action_checker"], f"check_{check}").return_value = OK
    camera = MockCamera(np.zeros((4, 4, 3), np.uint8), np.ones((4, 4), np.uint16))
    pipeline = Pipeline(camera, **m, max_replans=2, settle_time=0, **options)
    return pipeline, SimpleNamespace(**m)


def test_success_picks_the_object_and_places_on_the_target():
    pipeline, m = make_pipeline()
    assert pipeline.run("task")
    assert [c.args[1] for c in m.obj_detector.detect.call_args_list] == ["cup", "plate"]
    m.action_wrapper.pick.assert_called_once()
    m.action_wrapper.place.assert_called_once()


def test_failed_effect_is_retried_then_replanned_and_never_places():
    pipeline, m = make_pipeline()
    m.action_checker.check_effect.return_value = BAD
    assert not pipeline.run("task")
    assert m.action_wrapper.pick.call_count == 4  # 2 retries x 2 plans
    m.action_wrapper.place.assert_not_called()


def test_incomplete_task_fails_even_with_an_empty_plan():
    pipeline, m = make_pipeline(actions=())
    m.action_checker.check_task_completion.return_value = BAD
    assert not pipeline.run("task")
    assert m.task_parser.parse_task.call_count == 2


@pytest.mark.parametrize("problem", ["precondition", "missing", "no_grasp", "rejected"])
def test_robot_does_not_move_on_a_bad_pick(problem):
    pipeline, m = make_pipeline()
    if problem == "precondition":
        m.action_checker.check_precondition.return_value = BAD
    elif problem == "missing":
        m.obj_detector.detect.return_value.objects = []
    elif problem == "no_grasp":
        m.grasp_planner.plan_grasp.side_effect = NoGraspError("tilted")
    else:
        m.grasp_planner.plan_grasp.return_value.evaluation = {"action": "REJECT_GRASP"}
    assert not pipeline.run("task")
    m.action_wrapper.pick.assert_not_called()


def test_hardware_errors_stop_the_run():
    pipeline, m = make_pipeline()
    m.action_wrapper.pick.side_effect = RuntimeError("gripper")
    with pytest.raises(RuntimeError, match="gripper"):
        pipeline.run("task")
    m.action_wrapper.pick.assert_called_once()


def test_wrist_camera_uses_the_pose_at_capture_time():
    pipeline, m = make_pipeline(actions=[PICK], which_camera="RealSense")
    assert pipeline.run("task")
    pose = m.action_wrapper.get_eef_pose.return_value
    assert m.grasp_planner.plan_grasp.call_args.kwargs["cur_eef_pose"] is pose
    assert m.action_wrapper.pick.call_args.args[1] is pose


def test_offline_example_runs_end_to_end(monkeypatch, tmp_path, capsys):
    """Real parser, detector, planners, checker, and motion code; shipped configs."""
    monkeypatch.setenv("AGENTICLAB_OUTPUT_DIR", str(tmp_path))
    script = str(repo_root() / "examples" / "replay_pipeline.py")
    monkeypatch.setattr(sys, "argv", [script, "--mock"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(script, run_name="__main__")
    assert exit_info.value.code == 0
    lines = capsys.readouterr().out.splitlines()
    grippers = [line for line in lines if line.startswith("gripper")]
    assert grippers == [
        f"gripper: {a}" for a in ("open", "open", "close", "open", "open")
    ]
