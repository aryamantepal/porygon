"""CodexCliChat with the CLI stubbed: inputs, controls, and reported usage."""

import json
import subprocess

from agents.models import CodexCliChat, Message


def _events(text, **extra):
    events = [
        {"type": "thread.started", "thread_id": "thread-1"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": text}},
        {"type": "turn.completed", "usage": {"input_tokens": 12, "output_tokens": 4}, "model": "gpt-codex-served"} | extra,
    ]
    return "\n".join(json.dumps(event) for event in events) + "\n"


def _stub(monkeypatch, stdout):
    seen = {}

    def run(command, *, input, **kwargs):
        seen["command"], seen["input"], seen["kwargs"] = command, input, kwargs
        return subprocess.CompletedProcess(command, 0, stdout, "")

    monkeypatch.setattr(subprocess, "run", run)
    return seen


def test_sends_system_prompt_images_and_disables_tools(monkeypatch):
    seen = _stub(monkeypatch, _events("UP"))
    call = CodexCliChat("gpt-configured").chat(
        [Message("system", "SYS"), Message("user", "go", (b"png",))], think=False
    )
    command = seen["command"]
    assert command[command.index("-c") + 1].startswith("model_reasoning_effort=none")
    assert "--ephemeral" in command and "--ignore-user-config" in command and "--ignore-rules" in command
    assert "--disable" in command and "shell_tool" in command and "unified_exec" in command
    assert "-c" in command and "tools={}" in command
    assert 'approval_policy="never"' in command
    assert command[command.index("-c", command.index("-c") + 1) + 1].startswith("model_instructions_file=")
    image_path = command[command.index("--image") + 1]
    assert image_path.endswith("image-0.png")
    assert seen["input"] == "go"
    assert seen["kwargs"]["cwd"] != "."
    assert (call.output, call.prompt_tokens, call.completion_tokens, call.model) == (
        "UP", 12, 4, "gpt-codex-served"
    )


def test_think_uses_configured_effort_and_tags_turns(monkeypatch):
    seen = _stub(monkeypatch, _events("x"))
    CodexCliChat(effort="high").chat([Message("user", "a"), Message("assistant", "b")], think=True)
    assert "model_reasoning_effort=high" in seen["command"]
    assert seen["input"] == "[user]\na\n\n[assistant]\nb"


def test_stops_cut_output_and_missing_usage_stays_none(monkeypatch):
    _stub(monkeypatch, _events("look\nAction 2: UP\nObservation 2: ..."))
    call = CodexCliChat().chat([Message("user", "u")], think=False, stop=["\nObservation 2:"])
    assert call.output == "look\nAction 2: UP"
    _stub(monkeypatch, _events("answer", usage={}, model=None))
    call = CodexCliChat("gpt-configured").chat([Message("user", "u")], think=False)
    assert call.prompt_tokens is None and call.completion_tokens is None and call.model == "gpt-configured"


def test_errors_are_logged_not_raised(monkeypatch):
    _stub(monkeypatch, "not json")
    call = CodexCliChat().chat([Message("user", "u")], think=False)
    assert call.output == "" and call.error


def test_a_retry_error_before_a_completed_turn_is_not_a_failure(monkeypatch):
    retry = json.dumps({"type": "error", "message": "Reconnecting... 1/5"}) + "\n"
    _stub(monkeypatch, "codex banner\n" + retry + _events("UP"))
    call = CodexCliChat().chat([Message("user", "u")], think=False)
    assert call.error is None and call.output == "UP"


def test_a_failed_turn_is_an_error(monkeypatch):
    _stub(monkeypatch, json.dumps({"type": "turn.failed", "error": {"message": "usage limit"}}) + "\n")
    call = CodexCliChat().chat([Message("user", "u")], think=False)
    assert call.output == "" and "usage limit" in call.error


def test_reasoning_tokens_count_as_output(monkeypatch):
    _stub(monkeypatch, _events("UP", usage={"input_tokens": 12, "output_tokens": 4, "reasoning_output_tokens": 2000}))
    assert CodexCliChat().chat([Message("user", "u")], think=True).completion_tokens == 2004
