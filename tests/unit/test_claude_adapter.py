from types import SimpleNamespace

import pytest
from PIL import Image

from agenticlab.core.llm import LLMClientFactory


def make_client(monkeypatch, stop_reason):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    config = {"model": "claude-opus-5-6", "api_key_env": "ANTHROPIC_API_KEY"}
    client = LLMClientFactory.create("claude", config)
    response = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text='{"success": true}'),
        ],
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=1, output_tokens=2),
    )
    monkeypatch.setattr(client, "_log_token_count", lambda total: None)
    monkeypatch.setattr(client.client.messages, "create", lambda **kwargs: response)
    return client


def test_reads_text_after_thinking(monkeypatch):
    result = make_client(monkeypatch, "end_turn").call("prompt")
    assert result == {"success": True, "token_usage": 3}


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_unfinished_reply_is_an_error(monkeypatch, stop_reason):
    with pytest.raises(RuntimeError, match=stop_reason):
        make_client(monkeypatch, stop_reason).call("prompt")


def test_jpeg_input_is_labeled_as_the_png_that_is_sent(monkeypatch, tmp_path):
    Image.new("RGB", (4, 4)).save(tmp_path / "a.jpg")
    client = make_client(monkeypatch, "end_turn")
    message = client._build_messages("prompt", Image.open(tmp_path / "a.jpg"))
    assert message[0]["content"][0]["source"]["media_type"] == "image/png"
