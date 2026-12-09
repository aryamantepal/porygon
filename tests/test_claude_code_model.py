"""ClaudeCodeChat with the CLI stubbed: what it sends, and what it makes of the reply."""

import json
import subprocess

from agents.models import ClaudeCodeChat, Message


def _result(text, **extra):
    usage = {"input_tokens": 3, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 50, "output_tokens": 7}
    line = {"type": "result", "is_error": False, "result": text, "usage": usage, "modelUsage": {"claude-opus-5-5": {}}}
    return json.dumps({"type": "system"}) + "\n" + json.dumps(line | extra) + "\n"


def _stub(monkeypatch, stdout):
    seen = {}

    def run(command, *, input, **kwargs):
        seen["command"], seen["input"] = command, json.loads(input)
        if "--system-prompt-file" in command:
            with open(command[command.index("--system-prompt-file") + 1], encoding="utf-8") as handle:
                seen["system"] = handle.read()
        return subprocess.CompletedProcess(command, 0, stdout, "")

    monkeypatch.setattr(subprocess, "run", run)
    return seen


def test_sends_system_prompt_images_and_no_tools(monkeypatch):
    seen = _stub(monkeypatch, _result("UP"))
    call = ClaudeCodeChat().chat([Message("system", "SYS"), Message("user", "go", (b"png",))], think=False)
    command = seen["command"]
    assert seen["system"] == "SYS" and "--system-prompt" not in command
    assert command[command.index("--tools") + 1] == ""
    assert command[command.index("--effort") + 1] == "low"
    content = seen["input"]["message"]["content"]
    assert [block["type"] for block in content] == ["image", "text"]
    assert content[1]["text"] == "go"
    assert (call.output, call.prompt_tokens, call.completion_tokens, call.model) == ("UP", 153, 7, "claude-opus-5-5")


def test_think_uses_effort_and_turns_are_tagged(monkeypatch):
    seen = _stub(monkeypatch, _result("x"))
    ClaudeCodeChat(effort="high").chat([Message("user", "a"), Message("assistant", "b")], think=True)
    command = seen["command"]
    assert command[command.index("--effort") + 1] == "high"
    texts = [block["text"] for block in seen["input"]["message"]["content"]]
    assert texts == ["[user]\na", "[assistant]\nb"]


def test_stops_cut_the_output(monkeypatch):
    _stub(monkeypatch, _result("look\nAction 2: UP\nObservation 2: ..."))
    call = ClaudeCodeChat().chat([Message("user", "u")], think=False, stop=["\nObservation 2:"])
    assert call.output == "look\nAction 2: UP"
    _stub(monkeypatch, _result("\nUP\nmore"))
    assert ClaudeCodeChat().chat([Message("user", "u")], think=False, stop=["\n"]).output == "UP"


def test_errors_are_logged_not_raised(monkeypatch):
    _stub(monkeypatch, _result("usage limit reached", is_error=True))
    call = ClaudeCodeChat().chat([Message("user", "u")], think=False)
    assert call.output == "" and "usage limit" in call.error


def test_no_result_line_reports_stderr(monkeypatch):
    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, "", "Not logged in")

    monkeypatch.setattr(subprocess, "run", run)
    call = ClaudeCodeChat().chat([Message("user", "u")], think=False)
    assert call.output == "" and "Not logged in" in call.error


def test_the_model_that_answered_is_the_one_that_wrote_most(monkeypatch):
    usage = {"claude-haiku-5-5": {"outputTokens": 3}, "claude-opus-5-5": {"outputTokens": 90}}
    _stub(monkeypatch, _result("UP", modelUsage=usage))
    assert ClaudeCodeChat().chat([Message("user", "u")], think=False).model == "claude-opus-5-5"
