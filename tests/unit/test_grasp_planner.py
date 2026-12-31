from __future__ import annotations

from typing import Any, Dict, Optional, Union

import numpy as np
import pytest
from PIL import Image

from agenticlab.core.llm import BaseLLMClient
from agenticlab.core.perception.graspnet_wrapper import GraspNetWrapper
from agenticlab.core.planning.grasp_planner import GraspPlanner, mask_from_bbox


class _MockLLMClient(BaseLLMClient):
    def __init__(self, response: Dict[str, Any]):
        super().__init__({"model": "mock"})
        self._response = response
        self.last_prompt: Optional[str] = None

    def call(
        self,
        prompt: str,
        image: Optional[Union[Image.Image, list]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        self.last_prompt = prompt
        return dict(self._response)

    def _build_messages(
        self,
        prompt: str,
        image: Optional[Union[Image.Image, list]] = None,
    ) -> list:
        return [{"role": "user", "content": prompt}]


def _make_planner(llm, tmp_path, **overrides):
    cfg = {
        "GraspPlanner": {
            "output_dir": str(tmp_path / "grasp_planner"),
            "evaluation_prompt": ("target={target_object}\ntask={task_description}\n"),
            "use_vlm_for_grasp_evaluation": True,
            **overrides,
        }
    }
    return GraspPlanner(llm_client=llm, cfg=cfg)


def test_evaluate_grasp_with_mock_llm(tmp_path):
    llm = _MockLLMClient({"grasp_quality": "good", "score": 0.9})
    planner = _make_planner(llm, tmp_path)

    img_path = tmp_path / "grasp_viz.png"
    Image.new("RGB", (8, 8), color=(0, 0, 0)).save(img_path)

    result = planner.evaluate_grasp(
        grasp_image_path=str(img_path),
        target_object="red cube",
        task_description="pick up the red cube",
    )

    assert result["grasp_quality"] == "good"
    assert "elapsed_time" in result
    assert "target=red cube" in llm.last_prompt
    assert "task=pick up the red cube" in llm.last_prompt


def test_mask_from_bbox_adds_margin_and_clips_to_image():
    mask = mask_from_bbox([5, 40, 20, 95], (100, 200))
    rows, cols = np.nonzero(mask)
    assert (rows.min(), rows.max(), cols.min(), cols.max()) == (30, 99, 0, 30)
    assert not mask_from_bbox([-50, -50, -20, -20], (100, 200)).any()


class _FakeBackend:
    def predict(self, color, depth, mask, camera_cfg, which_camera, **kwargs):
        self.call = dict(kwargs, mask=mask, camera_cfg=camera_cfg)
        image = np.zeros((4, 4, 3), dtype=np.uint8) if kwargs["render"] else None
        return np.array([0.1, 0.2, 0.3]), np.eye(3), 0.05, image


@pytest.mark.parametrize("evaluate", [True, False])
def test_plan_grasp(tmp_path, evaluate):
    planner = _make_planner(
        _MockLLMClient({"score": 0.9}),
        tmp_path,
        use_vlm_for_grasp_evaluation=evaluate,
        visualize_grasp=False,
    )
    planner._grasp_backend = backend = _FakeBackend()
    pose = np.eye(4)

    grasp = planner.plan_grasp(
        Image.new("RGB", (200, 100)),
        np.ones((100, 200), dtype=np.uint16),
        [50, 40, 60, 45],
        "cube",
        "pick",
        which_camera="RealSense",
        cur_eef_pose=pose,
    )

    assert grasp.translation == [0.1, 0.2, 0.3]
    assert grasp.width == 0.05
    assert backend.call["cur_eef_pose"] is pose
    assert backend.call["camera_cfg"]["factor_depth"] == 10000.0
    assert backend.call["render"] is evaluate
    assert (grasp.evaluation is not None) is evaluate
    assert (grasp.visualization_path is not None) is evaluate


def test_backend_is_local_unless_server_url_is_set(tmp_path):
    local = _make_planner(_MockLLMClient({}), tmp_path)
    assert isinstance(local._get_grasp_backend(), GraspNetWrapper)
    assert local._get_grasp_backend() is local._get_grasp_backend()

    remote = _make_planner(
        _MockLLMClient({}), tmp_path, graspnet_server_url="http://gpu:8010/"
    )
    assert remote._get_grasp_backend().url == "http://gpu:8010/predict"
