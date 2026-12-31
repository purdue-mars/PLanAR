from unittest.mock import MagicMock

import pytest
import yaml
from PIL import Image

from agenticlab.core.paths import config_path


def test_import_obj_detector():
    import agenticlab.core.perception.obj_detector  # noqa: F401


def test_obj_detector_unknown_backend_raises():
    from agenticlab.core.perception.obj_detector import ObjectDetector

    detector = ObjectDetector({"ObjDetector": {"method": "doesnotexist"}})
    try:
        detector.detect(None, "x")  # type: ignore[arg-type]
    except ValueError as e:
        assert "Unsupported detection method" in str(e)


@pytest.mark.parametrize(
    "model, bbox, center",
    [
        ("claude-opus-5-6", [100, 200, 300, 400], [200, 300]),
        ("gemini-3-flash-preview", [20, 20, 60, 40], [40, 30]),
    ],
)
def test_vlm_boxes_become_pixels(monkeypatch, tmp_path, model, bbox, center):
    from agenticlab.core.perception.obj_detector import ObjectDetector

    monkeypatch.setenv("AGENTICLAB_OUTPUT_DIR", str(tmp_path))
    llm = MagicMock(model_name=model)
    llm.call.return_value = {
        "objects": [
            {"label": "cup", "bounding_box": [100, 200, 300, 400]},
            {"label": "no box"},
        ]
    }
    cfg = yaml.safe_load(config_path("obj_detector_config.yaml").read_text())
    result = ObjectDetector(cfg, llm).detect(Image.new("RGB", (200, 100)), "cup")
    assert [(o["bbox"], o["center_point"]) for o in result.objects] == [(bbox, center)]
    assert "detect cup" in llm.call.call_args.kwargs["prompt"]
