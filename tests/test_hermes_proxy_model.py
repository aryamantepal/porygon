"""HermesProxyChat with urlopen stubbed: request shape, auth, reasoning_effort, usage, and errors."""

import base64
import io
import json
import urllib.error
import urllib.request

import pytest

from agents.models import HermesProxyChat, Message
from experiments.run import make_model


def _reply(content="UP", *, model="google/gemini-4-neon", reasoning_content=None, prompt_tokens=42, completion_tokens=15):
    message = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    return {
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


def _stub(monkeypatch, payload):
    seen = {}

    class _Response:
        def __init__(self, body: bytes):
            self._stream = io.BytesIO(body)

        def read(self, *args):
            return self._stream.read(*args)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def urlopen(request, timeout=None):
        seen["url"] = request.full_url
        seen["headers"] = dict(request.header_items())
        seen["body"] = json.loads(request.data.decode("utf-8"))
        seen["timeout"] = timeout
        return _Response(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return seen


def test_sends_system_prompt_images_auth_and_low_effort_when_not_thinking(monkeypatch):
    monkeypatch.setenv("HERMES_PROXY_TOKEN", "test-secret-token")
    seen = _stub(monkeypatch, _reply("UP"))
    call = HermesProxyChat().chat(
        [Message("system", "SYS"), Message("user", "go", (b"png-bytes",))],
        think=False,
        stop=["\n"],
    )
    assert seen["url"] == "http://127.0.0.1:8645/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer test-secret-token"
    assert seen["body"]["model"] == "google/gemini-4-neon"
    assert seen["body"]["reasoning_effort"] == "low"
    assert seen["body"]["max_tokens"] == 8192
    assert seen["body"]["stop"] == ["\n"]
    assert seen["body"]["messages"][0] == {"role": "system", "content": "SYS"}
    user_content = seen["body"]["messages"][1]["content"]
    assert user_content[0] == {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{base64.b64encode(b'png-bytes').decode()}"},
    }
    assert user_content[1] == {"type": "text", "text": "go"}
    assert (call.output, call.thinking, call.prompt_tokens, call.completion_tokens, call.model, call.error) == (
        "UP", None, 42, 15, "google/gemini-4-neon", None,
    )


def test_think_true_sends_medium_effort_and_captures_reasoning(monkeypatch, tmp_path):
    monkeypatch.delenv("HERMES_PROXY_TOKEN", raising=False)
    token_path = tmp_path / "proxy_token"
    token_path.write_text("file-token\n", encoding="utf-8")
    seen = _stub(monkeypatch, _reply("DOWN", reasoning_content="stairs are south"))
    call = HermesProxyChat(token_file=str(token_path)).chat(
        [Message("user", "a"), Message("assistant", "b"), Message("user", "c")],
        think=True,
    )
    assert seen["headers"]["Authorization"] == "Bearer file-token"
    assert seen["body"]["reasoning_effort"] == "medium"
    assert "stop" not in seen["body"]
    assert seen["body"]["messages"] == [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ]
    assert call.output == "DOWN"
    assert call.thinking == "stairs are south"


@pytest.mark.parametrize("bad", ["none", "minimal"])
def test_rejects_none_and_minimal_reasoning_effort(bad):
    with pytest.raises(ValueError):
        HermesProxyChat(fast_effort=bad)
    with pytest.raises(ValueError):
        HermesProxyChat(effort=bad)


def test_http_and_missing_token_errors_are_logged_not_raised(monkeypatch, tmp_path):
    monkeypatch.delenv("HERMES_PROXY_TOKEN", raising=False)
    missing = HermesProxyChat(token_file=str(tmp_path / "does_not_exist")).chat([Message("user", "u")], think=False)
    assert missing.output == "" and missing.error and "proxy token not found" in missing.error

    monkeypatch.setenv("HERMES_PROXY_TOKEN", "test-token")

    def fail(request, timeout=None):
        raise urllib.error.HTTPError(
            request.full_url, 400, "Bad Request", {}, io.BytesIO(b'{"error":{"message":"bad effort"}}'),
        )

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    call = HermesProxyChat().chat([Message("user", "u")], think=False)
    assert call.output == "" and call.error and "HTTP 400" in call.error and "bad effort" in call.error


def _fail_then_answer(monkeypatch, *failures):
    """urlopen raises each failure in turn, then answers; sleeps are recorded instead of slept."""
    monkeypatch.setenv("HERMES_PROXY_TOKEN", "test-token")
    _stub(monkeypatch, _reply("UP"))
    answer, left, bodies, slept = urllib.request.urlopen, list(failures), [], []

    def urlopen(request, timeout=None):
        bodies.append(request.data)
        if left:
            raise left.pop(0)
        return answer(request, timeout)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr("agents.models.time.sleep", slept.append)
    return bodies, slept


def _http(code):
    return urllib.error.HTTPError("http://proxy", code, "x", {}, io.BytesIO(b"{}"))


def test_a_passing_upstream_failure_is_retried_with_the_same_request(monkeypatch, capsys):
    bodies, slept = _fail_then_answer(monkeypatch, _http(503), TimeoutError("slow"), _http(429))
    call = HermesProxyChat(retry_seconds=180).chat([Message("user", "u")], think=False)
    assert (call.output, call.error) == ("UP", None)
    assert len(bodies) == 4 and len(set(bodies)) == 1 and slept == [2, 5, 10]
    assert capsys.readouterr().err.count("proxy call failed") == 3


@pytest.mark.parametrize("failure", [_http(400), _http(401), urllib.error.URLError(ConnectionRefusedError(61, "refused"))])
def test_a_dead_proxy_or_a_refused_request_is_not_retried(monkeypatch, failure):
    bodies, slept = _fail_then_answer(monkeypatch, failure)
    call = HermesProxyChat(retry_seconds=180).chat([Message("user", "u")], think=False)
    assert call.error and len(bodies) == 1 and slept == []


def test_retries_are_off_by_default_and_end_when_the_time_is_spent(monkeypatch):
    bodies, _ = _fail_then_answer(monkeypatch, *[_http(502) for _ in range(9)])
    assert "HTTP 502" in HermesProxyChat().chat([Message("user", "u")], think=False).error and len(bodies) == 1
    assert "HTTP 502" in HermesProxyChat(retry_seconds=6).chat([Message("user", "u")], think=False).error
    assert len(bodies) == 3 + 1  # the sleeps are stubbed, so the clock stays near 0: delays 2 and 5 fit, 10 does not


def test_after_giving_up_later_calls_try_once_until_one_gets_through(monkeypatch):
    bodies, _ = _fail_then_answer(monkeypatch, *[_http(502) for _ in range(5)])
    chat = HermesProxyChat(retry_seconds=6)
    tries = []
    for _ in range(4):
        before = len(bodies)
        chat.chat([Message("user", "u")], think=False)
        tries.append(len(bodies) - before)
    assert tries == [3, 1, 1, 1] and chat._gave_up is False


def test_make_model_wires_hermes_proxy():
    model = make_model({
        "provider": "hermes_proxy",
        "id": "google/gemini-4-neon",
        "max_tokens": 8192,
        "effort": "medium",
        "fast_effort": "low",
    })
    assert isinstance(model, HermesProxyChat)
    assert model.model_id == "google/gemini-4-neon"
    assert model.max_tokens == 8192
    assert model.effort == "medium"
    assert model.fast_effort == "low"


def test_gemini_chain2_config_wires_cleanly():
    from pathlib import Path

    from evaluation.goals import Chain, goal_from_dict
    from experiments.run import make_player

    config = Path(__file__).resolve().parent.parent / "experiments/gemini/firered_gemini4neon_chain2_crystal_harness.json"
    spec = json.loads(config.read_text(encoding="utf-8"))
    model = make_model(spec["model"])
    make_player(spec["agent"], model)
    chain = goal_from_dict(spec["goal"])
    assert isinstance(model, HermesProxyChat)
    assert isinstance(chain, Chain)
    assert spec["environment"]["mode"] == "structured"
    assert spec["trials"] == 1
    assert [level.max_steps for level in chain.levels] == [60, 60, 400, 1200]
    assert spec["budgets"]["max_steps"] == 1720
