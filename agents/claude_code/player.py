"""Claude Code as a player: `claude -p` plays through five MCP tools, one session at a time.

The runner owns the loop (observe, decide, step) and the player owns a `claude`
subprocess. Claude Code is the one that wants to loop, so the control flow is
inverted: Claude Code calls `press`, and the player holds that call open until
the runner has stepped the environment.

    runner --decide()--> player --serves tool calls on a Unix socket--> mcp_bridge.py <--stdio--> claude -p
                          press: return it as the Decision, keep the call pending
    runner --step(action)--> env
    runner --decide()--> player answers the pending press with the new screen, serves more calls

Everything happens on the runner's thread inside `decide`, so there are no locks and the
emulator is never touched except by the runner. `observe` and `get_progress` are
read-only. Every press is a Decision, so steps.jsonl logs it as for any other player.

Overnight: a session ends when Claude Code stops, hits its press limit, hangs, or runs out
of its dollar budget. The next `decide` starts a fresh session from the same emulator state
(the trial never resets) whose only memory is the notes file. The runner stops the run on
goal met, step budget, or wall clock; the player adds a total cost cap through `stop_reason`.
"""

from __future__ import annotations

import base64
import json
import select
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from agents.claude_code.mcp_bridge import SERVER_NAME, TOOL_NAMES
from agents.claude_code.prompts import SYSTEM, first_message
from agents.common import describe_actions, render_observation
from agents.models import ModelCall
from agents.protocol import Decision, Review, TrialOutcome
from environments.protocol import Action, Observation, Progress

BRIDGE = Path(__file__).with_name("mcp_bridge.py")
MAX_NOTES_CHARS = 20_000
WIND_DOWN_SECONDS = 120.0  # after the press limit, how long the model gets to save notes and stop


class ClaudeCodePlayer:
    name = "claude_code"

    def __init__(
        self,
        *,
        notes_path: Path,
        model: str = "opus",
        effort: str = "medium",
        max_cost_usd: float = 5.0,  # all sessions together; low on purpose, raise it in the config
        session_cost_usd: float = 1.0,  # one session, passed to claude as --max-budget-usd
        session_presses: int = 150,  # a long session fills its context with screens; a fresh one starts from the notes
        request_timeout: float = 600.0,  # silence from a session for this long means it is hung
        max_failed_sessions: int = 3,  # in a row, with no press: stop instead of burning the night
        command: Sequence[str] = ("claude",),  # tests put a stub here; the real `claude` is never run by tests
        read_progress: Callable[[], Progress] | None = None,  # the runner's environment `get_progress`, set by experiments/run.py
    ) -> None:
        self.notes_path = Path(notes_path)
        if self.notes_path.exists():  # notes from an earlier run would be memory this run never earned
            raise FileExistsError(f"{self.notes_path} already exists; move it away or set another notes_path")
        self.model, self.effort = model, effort
        self.max_cost_usd, self.session_cost_usd = max_cost_usd, session_cost_usd
        self.session_presses, self.request_timeout = session_presses, request_timeout
        self.max_failed_sessions = max_failed_sessions
        self.command = list(command)
        self.read_progress = read_progress
        self.cost_usd = 0.0
        self.sessions = 0
        self._goal = ""
        self._trial = -1
        self._observation: Observation | None = None
        self._legal: Sequence[Action] = ()
        self._work = Path(tempfile.mkdtemp(prefix="ccplayer-"))  # short path: Unix sockets cap near 100 characters
        self._server = socket.socket(socket.AF_UNIX)
        self._server.bind(str(self._work / "player.sock"))
        self._server.listen(1)  # open for the whole run: every trial's sessions connect here
        self._proc: subprocess.Popen | None = None
        self._conn: socket.socket | None = None
        self._buffer = b""
        self._pending = False  # a press is waiting for its reply
        self._notice = ""  # said once at the start of the next reply
        self._presses = 0  # in this session
        self._winding_down = False
        self._last_activity = 0.0
        self._empty_sessions = 0
        self._started = 0.0
        self._ended: list[dict[str, Any]] = []
        self._calls: list[ModelCall] = []

    def mechanisms(self) -> Mapping[str, bool]:
        return {"history": False, "thinking": True, "notes": True, "fresh_sessions": True}

    def start_trial(self, goal: str) -> None:
        """Each trial starts with no notes. The previous trial's notes are kept beside them as notes.trial-NNN.md."""
        self._trial += 1
        if self._trial > 0 and self.notes_path.exists():
            self.notes_path.rename(self.notes_path.with_name(f"{self.notes_path.stem}.trial-{self._trial - 1:03d}{self.notes_path.suffix}"))
        self._goal = goal
        self._notice, self._empty_sessions = "", 0

    def next_goal(self, goal: str) -> None:
        """A chain level was met. The session continues and hears the new goal in its next reply."""
        self._goal = goal
        self._notice = f"Goal updated: {goal}\n"

    def stop_reason(self) -> str:
        """Asked by the runner before each decision: why the run should stop now, or ""."""
        if self.cost_usd >= self.max_cost_usd:
            return "cost_cap"
        if self._empty_sessions >= self.max_failed_sessions:
            return "sessions_failing"
        return ""

    def decide(self, observation: Observation, legal_actions: Sequence[Action]) -> Decision:
        self._observation, self._legal = observation, legal_actions
        if self._pending:
            self._reply(self._observe_content(self._notice + self._after_press()))
            self._notice, self._pending = "", False
        while True:
            if self._proc is None:
                if self.stop_reason():
                    return self._decision(None)
                self._start_session()
            event = self._next_call()
            if event is None:  # the session ended
                self._finish_session()
                if self.stop_reason():
                    return self._decision(None)
                continue
            name, args = event
            action = self._serve(name, args)
            if action is not None:
                self._pending = True
                self._presses += 1
                return self._decision(action)

    def end_trial(self, outcome: TrialOutcome) -> Review:
        """Tell a waiting session the trial is over, give it a moment to exit (its cost arrives with its exit), and clean up."""
        if self._proc is not None:
            if self._pending:
                self._reply({"content": [{"type": "text", "text": f"The trial is over ({outcome.reason}). Stop now."}], "isError": False})
                self._pending = False
            try:
                self._proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._finish_session()
        return Review(trace={"cost_usd": self.cost_usd, "sessions": self.sessions}, calls=tuple(self._drain_calls()))

    # Tool calls

    def _serve(self, name: str, args: dict[str, Any]) -> Action | None:
        """Answer one tool call. A legal `press` is not answered: it is returned, and answered after the runner steps."""
        if name == "observe":
            self._reply(self._observe_content(""))
        elif name == "get_progress":
            progress = dict(self.read_progress()) if self.read_progress else {}
            self._reply(_text(json.dumps(progress, sort_keys=True)))
        elif name == "notes_read":
            self._reply(_text(self.notes_path.read_text(encoding="utf-8") if self.notes_path.is_file() else "(no notes yet)"))
        elif name == "notes_write":
            text = str(args.get("text", ""))[:MAX_NOTES_CHARS]
            self.notes_path.parent.mkdir(parents=True, exist_ok=True)
            self.notes_path.write_text(text, encoding="utf-8")
            self._reply(_text(f"Saved {len(text)} characters."))
        elif name == "press":
            if self._winding_down:
                self._reply(_text("This session is over. Save your notes with notes_write and stop.", error=True))
                return None
            by_key = {action.key.upper(): action for action in self._legal}
            action = by_key.get(str(args.get("button", "")).strip().upper())
            if action is None:
                self._reply(_text(f"Not a legal button. Legal buttons: {describe_actions(self._legal)}", error=True))
            return action
        return None

    def _after_press(self) -> str:
        if self._presses >= self.session_presses and not self._winding_down:
            self._winding_down = True
            return "Session limit reached. Save your notes with notes_write now, then stop. A fresh session continues from your notes.\n"
        return ""

    def _observe_content(self, prefix: str) -> dict[str, Any]:
        assert self._observation is not None
        snapshot, images = render_observation(self._observation)
        text = f"{prefix}Goal: {self._goal}\n{snapshot}\nLegal buttons: {describe_actions(self._legal)}"
        content: list[dict[str, Any]] = [{"type": "image", "data": base64.b64encode(i).decode(), "mimeType": "image/png"} for i in images]
        return {"content": [*content, {"type": "text", "text": text}], "isError": False}

    # Sessions

    def _start_session(self) -> None:
        budget = min(self.session_cost_usd, self.max_cost_usd - self.cost_usd)
        self.sessions += 1
        config = self._work / "mcp.json"
        config.write_text(json.dumps({"mcpServers": {SERVER_NAME: {"command": sys.executable, "args": [str(BRIDGE), "--socket", str(self._work / "player.sock")]}}}))
        system = self._work / "system.md"
        system.write_text(SYSTEM, encoding="utf-8")
        command = [
            *self.command, "--print", "--model", self.model, "--effort", self.effort, "--output-format", "json",
            "--mcp-config", str(config), "--strict-mcp-config", "--tools", "",
            "--allowedTools", *[f"mcp__{SERVER_NAME}__{tool}" for tool in TOOL_NAMES],
            "--setting-sources", "", "--no-session-persistence", "--system-prompt-file", str(system),
            "--max-budget-usd", f"{budget:.4f}",
        ]
        self._out = (self._work / f"session-{self.sessions}.json").open("w")
        self._proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=self._out, stderr=subprocess.STDOUT, text=True, cwd=self._work)
        self._proc.stdin.write(first_message(self._goal))
        self._proc.stdin.close()
        self._conn, self._buffer, self._presses, self._winding_down = None, b"", 0, False
        self._started = self._last_activity = time.monotonic()

    def _next_call(self) -> tuple[str, dict[str, Any]] | None:
        """The session's next tool call, or None once it has ended (exited, or hung and killed)."""
        while True:
            line = self._buffer.split(b"\n", 1)
            if len(line) == 2:
                self._buffer = line[1]
                request = json.loads(line[0])
                self._last_activity = time.monotonic()
                return request["tool"], request["args"]
            if self._proc.poll() is not None and self._conn is None:
                return None
            if time.monotonic() - self._last_activity > (WIND_DOWN_SECONDS if self._winding_down else self.request_timeout):
                self._proc.kill()
                return None
            watched = [self._conn or self._server]
            ready, _, _ = select.select(watched, [], [], 0.2)
            if not ready:
                if self._proc.poll() is not None:
                    return None
            elif self._conn is None:
                self._conn, _ = self._server.accept()
            else:
                data = self._conn.recv(65536)
                if not data:  # the bridge closed: Claude Code exited
                    self._proc.wait()
                    return None
                self._buffer += data

    def _reply(self, response: dict[str, Any]) -> None:
        self._conn.sendall((json.dumps(response) + "\n").encode())
        self._last_activity = time.monotonic()

    def _finish_session(self) -> None:
        """Collect the session's cost and usage from claude's JSON output and log it as one model call."""
        proc = self._proc
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        self._out.close()
        if self._conn is not None:
            self._conn.close()
        raw = Path(self._out.name).read_text(encoding="utf-8", errors="replace")
        result = _last_json_object(raw)
        failure = None
        if result is None or result.get("is_error"):
            failure = str((result or {}).get("result") or raw.strip()[-300:] or f"claude exited {proc.returncode} with no output")
        cost = float(result.get("total_cost_usd") or 0.0) if result else 0.0  # a killed session reports nothing; --max-budget-usd bounds it
        self.cost_usd += cost
        self._empty_sessions = self._empty_sessions + 1 if self._presses == 0 else 0
        usage = (result or {}).get("usage") or {}
        self._calls.append(
            ModelCall(
                model=self.model,
                messages=[{"role": "user", "content": first_message(self._goal)}],
                output=str((result or {}).get("result") or ""),
                thinking=None,
                prompt_tokens=sum(usage.get(k, 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")) or None,
                completion_tokens=usage.get("output_tokens"),
                latency_seconds=time.monotonic() - self._started,
                error=failure,
            )
        )
        self._ended.append({"session": self.sessions, "cost_usd": cost, "presses": self._presses, "error": failure})
        self._proc = self._conn = None

    def _decision(self, action: Action | None) -> Decision:
        trace = {"session": self.sessions, "session_presses": self._presses, "cost_usd_total": self.cost_usd, "sessions_ended": self._ended}
        self._ended = []
        return Decision(action=action, trace=trace, calls=tuple(self._drain_calls()))

    def _drain_calls(self) -> list[ModelCall]:
        calls, self._calls = self._calls, []
        return calls


def _text(text: str, *, error: bool = False) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": error}


def _last_json_object(raw: str) -> dict[str, Any] | None:
    for line in reversed(raw.strip().splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None
