"""Model clients. The model id is run config; the player never imports a server.

Every call returns a `ModelCall` holding the request and the raw output
verbatim, so a run log can show exactly what the model saw and said.
"""

from __future__ import annotations

import base64
import json
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class Message:
    role: str  # "system", "user", or "assistant"
    content: str
    images: Sequence[bytes] = field(default_factory=tuple)  # PNG bytes


@dataclass(frozen=True)
class ModelCall:
    model: str
    messages: Sequence[dict[str, Any]]  # images replaced by a count; the frame is logged separately
    output: str
    thinking: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_seconds: float
    error: str | None = None
    context_length: int | None = None  # the window the server was asked for; a prompt near it may have been cut


class ChatModel(Protocol):
    model_id: str

    def chat(self, messages: Sequence[Message], *, think: bool, stop: Sequence[str] = ()) -> ModelCall: ...


def loggable(messages: Sequence[Message]) -> list[dict[str, Any]]:
    return [
        {"role": m.role, "content": m.content, **({"images": len(m.images)} if m.images else {})}
        for m in messages
    ]


@dataclass
class OllamaChat:
    """A model served by Ollama's /api/chat."""

    model_id: str
    host: str = "http://localhost:11434"
    temperature: float = 0.0
    max_tokens: int = 512
    seed: int | None = 0  # first call's seed; each call adds one, so trials differ but the run replays
    timeout_seconds: float = 600.0
    context_length: int = 16384  # Ollama's default is 4096 and it truncates silently
    _calls: int = field(default=0, init=False, repr=False)

    def chat(self, messages: Sequence[Message], *, think: bool, stop: Sequence[str] = ()) -> ModelCall:
        seed = None if self.seed is None else self.seed + self._calls
        self._calls += 1
        body = {
            "model": self.model_id,
            "messages": [
                {
                    "role": m.role,
                    "content": m.content,
                    **({"images": [base64.b64encode(i).decode() for i in m.images]} if m.images else {}),
                }
                for m in messages
            ],
            "stream": False,
            "think": think,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
                "num_ctx": self.context_length,
                **({"seed": seed} if seed is not None else {}),
                **({"stop": list(stop)} if stop else {}),
            },
        }
        request = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                reply = json.load(response)
        except Exception as error:  # logged, not raised: a failed call is a data point
            return ModelCall(
                self.model_id, loggable(messages), "", None, None, None,
                time.perf_counter() - started, error=f"{type(error).__name__}: {error}",
            )
        message = reply.get("message", {})
        return ModelCall(
            model=self.model_id,
            messages=loggable(messages),
            output=message.get("content", ""),
            thinking=message.get("thinking") or None,
            prompt_tokens=reply.get("prompt_eval_count"),
            completion_tokens=reply.get("eval_count"),
            latency_seconds=time.perf_counter() - started,
            context_length=self.context_length,
        )


@dataclass
class ClaudeCodeChat:
    """A Claude model reached through the Claude Code CLI in print mode (`claude -p`), on the user's plan.

    The CLI runs with no tools, no MCP servers, no settings, no saved session,
    and our system prompt in place of its own, from an empty directory, so the
    model sees only the messages given. Its chat has no assistant turns or stop
    sequences: the non-system messages are sent as one user turn, each tagged
    with its role, and the output is cut at the first stop string. Thinking
    can't be turned off on current Opus, so `think=False` runs at `fast_effort`
    and the hidden thinking is billed but not returned.
    """

    model_id: str = "opus"
    effort: str = "medium"  # for think=True
    fast_effort: str = "low"  # for think=False
    timeout_seconds: float = 600.0
    workdir: str | None = None  # an empty folder; default: a fresh temp dir

    def chat(self, messages: Sequence[Message], *, think: bool, stop: Sequence[str] = ()) -> ModelCall:
        import subprocess
        import tempfile

        system = "\n\n".join(m.content for m in messages if m.role == "system") or "You are a helpful assistant."
        turns = [m for m in messages if m.role != "system"]
        content: list[dict[str, Any]] = []
        for m in turns:
            for image in m.images:
                data = base64.b64encode(image).decode()
                content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}})
            text = m.content if len(turns) == 1 else f"[{m.role}]\n{m.content}"
            content.append({"type": "text", "text": text})
        line = json.dumps({"type": "user", "message": {"role": "user", "content": content}})
        command = [
            "claude", "-p", "--model", self.model_id, "--effort", self.effort if think else self.fast_effort,
            "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
            "--tools", "", "--setting-sources", "", "--strict-mcp-config",
            "--no-session-persistence",
        ]
        started = time.perf_counter()
        try:
            with tempfile.TemporaryDirectory() as empty:
                system_file = f"{empty}/system-prompt.md"  # a file, not an argument: a long prompt passes the OS's argument cap
                with open(system_file, "w", encoding="utf-8") as handle:
                    handle.write(system)
                done = subprocess.run(
                    [*command, "--system-prompt-file", system_file], input=line + "\n", capture_output=True, text=True,
                    timeout=self.timeout_seconds, cwd=self.workdir or empty,
                )
            result = next((json.loads(l) for l in reversed(done.stdout.splitlines()) if '"type":"result"' in l.replace(" ", "")), None)
            if result is None:
                raise RuntimeError(f"claude exited {done.returncode} with no result: {done.stderr.strip()[:300]}")
            if result.get("is_error"):
                raise RuntimeError(str(result.get("result") or result.get("subtype")))
        except Exception as error:  # logged, not raised: a failed call is a data point
            return ModelCall(
                self.model_id, loggable(messages), "", None, None, None,
                time.perf_counter() - started, error=f"{type(error).__name__}: {error}",
            )
        output = result.get("result") or ""
        for s in stop:
            output = output.lstrip("\n").split(s)[0] if s == "\n" else output.split(s)[0]
        usage = result.get("usage") or {}
        prompt_tokens = sum(usage.get(k, 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        by_model = result.get("modelUsage") or {}  # a helper model may be listed too: the answer came from the one that wrote the most
        model = max(by_model, key=lambda name: (by_model[name] or {}).get("outputTokens", 0), default=self.model_id)
        return ModelCall(
            model=model,
            messages=loggable(messages),
            output=output,
            thinking=None,
            prompt_tokens=prompt_tokens,
            completion_tokens=usage.get("output_tokens"),
            latency_seconds=time.perf_counter() - started,
        )


@dataclass
class CodexCliChat:
    """A Codex model through `codex exec --json`, using the user's logged-in plan.

    Each call is ephemeral and starts in a fresh empty directory, with user config,
    project instructions, MCP, web search, and built-in tools disabled. The supplied
    system message replaces Codex's model instructions. `think=False` uses
    `fast_effort` (`none`: reasoning off); `think=True` uses `effort`.
    """

    model_id: str = "gpt-5.6-luna"
    effort: str = "medium"
    fast_effort: str = "none"
    timeout_seconds: float = 600.0

    def chat(self, messages: Sequence[Message], *, think: bool, stop: Sequence[str] = ()) -> ModelCall:
        import subprocess
        import tempfile

        system = "\n\n".join(m.content for m in messages if m.role == "system") or "You are a helpful assistant."
        turns = [m for m in messages if m.role != "system"]
        prompt_parts: list[str] = []
        images: list[bytes] = []
        for m in turns:
            for image in m.images:
                images.append(image)
            text = m.content if len(turns) == 1 else f"[{m.role}]\n{m.content}"
            prompt_parts.append(text)
        prompt = "\n\n".join(prompt_parts)
        started = time.perf_counter()
        try:
            with tempfile.TemporaryDirectory() as empty:
                instruction_path = f"{empty}/model-instructions.md"
                with open(instruction_path, "w", encoding="utf-8") as instructions:
                    instructions.write(system)
                command = [
                    "codex", "exec", "--json", "--ephemeral", "--ignore-user-config", "--ignore-rules",
                    "--skip-git-repo-check", "--sandbox", "read-only", "--model", self.model_id,
                    "--disable", "shell_tool", "--disable", "unified_exec", "--disable", "view_image",
                    "--disable", "browser_use", "--disable", "browser_use_external", "--disable", "computer_use",
                    "--disable", "sleep_tool", "--disable", "tool_suggest", "--disable", "apps",
                    "--disable", "enable_mcp_apps", "--disable", "code_mode", "--disable", "code_mode_host",
                    "--disable", "agent_message_board", "--disable", "plugins",
                    "-c", f"model_reasoning_effort={self.effort if think else self.fast_effort}",
                    "-c", f"model_instructions_file={json.dumps(instruction_path)}",
                    "-c", "include_environment_context=false", "-c", "include_environment_context_time=false",
                    "-c", "include_permissions_instructions=false", "-c", "include_apps_instructions=false",
                    "-c", "include_collaboration_mode_instructions=false", "-c", "tools={}",
                    "-c", "tools.update_plan.enabled=false", "-c", "tools.experimental_request_user_input.enabled=false",
                    "-c", 'web_search="disabled"', "-c", 'approval_policy="never"',
                ]
                for index, image in enumerate(images):
                    image_path = f"{empty}/image-{index}.png"
                    with open(image_path, "wb") as image_file:
                        image_file.write(image)
                    command.extend(["--image", image_path])
                done = subprocess.run(
                    command + ["-"], input=prompt, capture_output=True, text=True,
                    timeout=self.timeout_seconds, cwd=empty,
                )
            events = [json.loads(line) for line in done.stdout.splitlines() if line.lstrip().startswith("{")]  # skip banners and warnings
            completed = next((event for event in reversed(events) if event.get("type") == "turn.completed"), None)
            if completed is None:
                # an `error` event alone can be a stream retry ("Reconnecting... 1/5"), so it is fatal only with no completed turn
                failure = next((event for event in reversed(events) if event.get("type") in {"turn.failed", "error"}), None)
                if failure:
                    raise RuntimeError(str(failure.get("error") or failure.get("message") or failure))
                detail = done.stderr.strip() or done.stdout.strip() or f"codex exited {done.returncode} without a completed turn"
                raise RuntimeError(detail)
            if done.returncode or completed.get("is_error") or completed.get("status") == "failed":
                raise RuntimeError(str(completed.get("error") or completed.get("status") or done.stderr.strip()))
            output = "\n".join(
                event.get("item", {}).get("text", event.get("item", {}).get("content", ""))
                for event in events if event.get("type") == "item.completed"
                and event.get("item", {}).get("type") == "agent_message"
            )
        except Exception as error:  # logged, not raised: a failed call is a data point
            return ModelCall(
                self.model_id, loggable(messages), "", None, None, None,
                time.perf_counter() - started, error=f"{type(error).__name__}: {error}",
            )
        for s in stop:
            output = output.lstrip("\n").split(s)[0] if s == "\n" else output.split(s)[0]
        usage = completed.get("usage") or {}
        model = completed.get("model") or completed.get("model_id") or usage.get("model") or self.model_id
        return ModelCall(
            model=model,
            messages=loggable(messages),
            output=output,
            thinking=None,
            prompt_tokens=usage.get("input_tokens"),
            completion_tokens=_codex_output_tokens(usage),
            latency_seconds=time.perf_counter() - started,
        )


def _codex_output_tokens(usage: dict[str, Any]) -> int | None:
    """Answer plus reasoning tokens: Codex reports `reasoning_output_tokens` apart from `output_tokens`."""
    if usage.get("output_tokens") is None:
        return None
    return usage["output_tokens"] + (usage.get("reasoning_output_tokens") or 0)


@dataclass
class OpenAICompatibleChat:
    """A model behind an OpenAI-compatible /v1/chat/completions endpoint (vLLM, for example).

    `think` is accepted for the protocol and ignored: the served models used here have no
    separate reasoning channel, so the reply is the decision.
    """

    model_id: str
    host: str = "http://localhost:8000"
    temperature: float = 0.0
    max_tokens: int = 512
    seed: int | None = 0  # same convention as OllamaChat: each call adds one
    timeout_seconds: float = 600.0
    context_length: int | None = None  # set by the server (vLLM --max-model-len); recorded when given
    _calls: int = field(default=0, init=False, repr=False)

    def chat(self, messages: Sequence[Message], *, think: bool, stop: Sequence[str] = ()) -> ModelCall:
        seed = None if self.seed is None else self.seed + self._calls
        self._calls += 1
        body = {
            "model": self.model_id,
            "messages": [_openai_message(m) for m in messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **({"seed": seed} if seed is not None else {}),
            **({"stop": list(stop)} if stop else {}),
        }
        request = urllib.request.Request(
            f"{self.host}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                reply = json.load(response)
        except Exception as error:  # logged, not raised: a failed call is a data point
            return ModelCall(
                self.model_id, loggable(messages), "", None, None, None,
                time.perf_counter() - started, error=f"{type(error).__name__}: {error}",
            )
        usage = reply.get("usage") or {}
        return ModelCall(
            model=self.model_id,
            messages=loggable(messages),
            output=reply["choices"][0]["message"].get("content") or "",
            thinking=None,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_seconds=time.perf_counter() - started,
            context_length=self.context_length,
        )


def _openai_message(message: Message) -> dict[str, Any]:
    if not message.images:
        return {"role": message.role, "content": message.content}
    parts: list[dict[str, Any]] = [{"type": "text", "text": message.content}]
    parts += [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(image).decode()}}
        for image in message.images
    ]
    return {"role": message.role, "content": parts}


@dataclass
class ScriptedModel:
    """A stand-in model for tests: replies come from a function of the messages."""

    reply: Callable[[Sequence[Message]], str]
    model_id: str = "scripted"
    calls: list[ModelCall] = field(default_factory=list)

    def chat(self, messages: Sequence[Message], *, think: bool, stop: Sequence[str] = ()) -> ModelCall:
        call = ModelCall(self.model_id, loggable(messages), self.reply(messages), None, 0, 0, 0.0)
        self.calls.append(call)
        return call
