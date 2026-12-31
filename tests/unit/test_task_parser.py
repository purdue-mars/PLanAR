from __future__ import annotations

from typing import Any, Dict, Optional

import pytest
import yaml
from PIL import Image

from agenticlab.core.llm import BaseLLMClient
from agenticlab.core.paths import config_path, data_path
from agenticlab.core.planning.task_parser import TaskParser


class _MockLLMClient(BaseLLMClient):
    def __init__(self, response: Dict[str, Any]):
        # Only "model" is required by BaseLLMClient.validate_config()
        super().__init__({"model": "mock"})
        self._response = response

    def call(
        self,
        prompt: str,
        image: Optional[Image.Image] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return dict(self._response)

    def _build_messages(
        self,
        prompt: str,
        image: Optional[Image.Image] = None,
    ) -> list:
        return [{"role": "user", "content": prompt}]


def test_task_parser_mock_smoke():
    llm = _MockLLMClient(
        {
            "objects_identified": ["cup"],
            "reasoning": "mock reasoning",
            "action_sequence": ["pick(cup)"],
            "token_usage": 1,
        }
    )
    cfg = {
        "TaskParser": {
            "use_pddl": False,
            "prompt_template": "{task_description}",
            "output_dir": "output/task_parser_test",
        }
    }
    parser = TaskParser(llm_client=llm, cfg=cfg)
    img = Image.new("RGB", (4, 4), color=(0, 0, 0))
    plan = parser.parse_task("pick up the cup", img)
    assert plan.action_sequence == ["pick(cup)"]
    assert plan.objects_identified == ["cup"]


FAKE_PLANNER = """
import sys
plan = sys.argv[sys.argv.index("--plan-file") + 1]
for i, text in enumerate({plans!r}, 1):
    open(f"{{plan}}.{{i}}", "w").write(text)
"""


@pytest.fixture
def pddl_parser(monkeypatch, tmp_path):
    """The shipped config, except for the planner path."""
    monkeypatch.setenv("AGENTICLAB_OUTPUT_DIR", str(tmp_path))
    cfg = yaml.safe_load(config_path("task_parser_config.yaml").read_text())
    planner = tmp_path / "planner dir" / "fake.py"
    cfg["TaskParser"]["pddl_cfg"]["fast_downward_path"] = str(planner)
    domain = data_path("pddl", "domains", "stack_domain.pddl").read_text()
    problem = data_path("pddl", "domains", "stack_example.pddl").read_text()
    llm = _MockLLMClient({"updated_domain": domain, "problem_pddl": problem})
    return TaskParser(llm_client=llm, cfg=cfg), planner


IMAGE = Image.new("RGB", (4, 4))


def test_pddl_plan_is_the_shortest_and_never_an_old_one(pddl_parser):
    parser, planner = pddl_parser
    planner.parent.mkdir()
    long_plan = (
        "(pick a b)\n(place-on-object a c)\n(pick a c)\n; cost = 3 (unit cost)\n"
    )
    short_plan = "(pick a b)\n(place-on-object a c)\n; cost = 2 (unit cost)\n"
    planner.write_text(FAKE_PLANNER.format(plans=[long_plan, short_plan]))
    plan = parser.parse_task("stack", IMAGE)
    assert plan.action_sequence == ["(pick a b)", "(place-on-object a c)"]
    assert "(holding a)" in plan.action_details[0]["effect"]
    assert "?" not in str(plan.action_details)
    assert plan.goal_conditions[0] == "(on-top-of blue-cube blue-mat)"
    parser.save_results(plan, IMAGE)

    planner.write_text(FAKE_PLANNER.format(plans=[]))
    assert parser.parse_task("stack", IMAGE).action_sequence == []


def test_missing_fast_downward_is_reported(pddl_parser):
    with pytest.raises(RuntimeError, match="Install Fast Downward"):
        pddl_parser[0].parse_task("stack", IMAGE)
