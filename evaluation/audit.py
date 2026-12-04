"""Audit tooling shared by every harness: budgets, deterministic trajectories, offline replay reports.

- `BudgetEnforcer` counts steps, decisions, model calls, tokens, and wall clock against one
  `Budgets`, so the runner and any harness agree on when a trial is over.
- `BudgetedModel` wraps any `ChatModel`, so the model-call and token budgets also hold inside
  a single decision (retries, critics, refiners), not just between decisions. Every harness
  (direct, react, reflexion, voyager, crystal_harness, continual) talks to the model through
  this one wrapper.
- `TrajectoryRecorder` writes a deterministic JSONL trajectory: state hashes, tool calls, and
  milestone timestamps. Given the same events and the same clock it writes the same bytes.
- `replay_report` reads a recorded trajectory (or a runner trial's `steps.jsonl`) offline and
  flags loops (repeated states, action cycles, stagnation) and wasted tokens (spent on invalid
  or no-effect decisions, or re-asking an identical prompt).

    uv run python -m experiments.audit_replay runs/gridworld-7b-v2-react --trial 0
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agents.models import ChatModel, ModelCall
from agents.protocol import Decision
from evaluation.runner import Budgets


def state_hash(value: Any) -> str:
    """A stable hash of any JSON-able value: key order and whitespace never matter."""
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass
class BudgetEnforcer:
    """One counter for every budget in a `Budgets`. `stop_reason()` names the first budget
    that ran out, with the same semantics as the runner's, so an audit and a run agree."""

    budgets: Budgets
    clock: Callable[[], float] = time.perf_counter
    steps: int = 0
    decisions: int = 0
    model_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    _started: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._started = self.clock()

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def elapsed(self) -> float:
        return self.clock() - self._started

    def record_step(self) -> None:
        self.steps += 1

    def record_decision(self, calls: Sequence[ModelCall] = ()) -> None:
        self.decisions += 1
        for call in calls:
            self.record_call(call)

    def record_call(self, call: ModelCall) -> None:
        self.model_calls += 1
        self.prompt_tokens += call.prompt_tokens or 0
        self.completion_tokens += call.completion_tokens or 0

    def stop_reason(self) -> str:
        """Empty if no budget is spent, else the name of the first one that is."""
        b = self.budgets
        if self.steps >= b.max_steps:
            return "max_steps"
        if self.decisions >= b.decisions:
            return "max_decisions"
        if b.max_model_calls is not None and self.model_calls >= b.max_model_calls:
            return "max_model_calls"
        if b.max_tokens is not None and self.tokens >= b.max_tokens:
            return "max_tokens"
        if b.max_wall_seconds is not None and self.elapsed >= b.max_wall_seconds:
            return "max_wall_seconds"
        return ""

    @property
    def exhausted(self) -> bool:
        return bool(self.stop_reason())


class BudgetedModel:
    """A `ChatModel` that refuses to run past the model-call and token budgets.

    When a budget is spent the call is not made; an error `ModelCall` is returned instead,
    so the harness sees a failed call (a data point) and its parser turns it into no action.
    """

    def __init__(self, model: ChatModel, enforcer: BudgetEnforcer) -> None:
        self.model = model
        self.enforcer = enforcer

    @property
    def model_id(self) -> str:
        return self.model.model_id

    def chat(self, messages, *, think: bool, stop: Sequence[str] = ()) -> ModelCall:
        budget = self.enforcer.budgets
        if budget.max_model_calls is not None and self.enforcer.model_calls >= budget.max_model_calls:
            return self._refused("max_model_calls")
        if budget.max_tokens is not None and self.enforcer.tokens >= budget.max_tokens:
            return self._refused("max_tokens")
        call = self.model.chat(messages, think=think, stop=stop)
        self.enforcer.record_call(call)
        return call

    def _refused(self, reason: str) -> ModelCall:
        return ModelCall(self.model.model_id, [], "", None, None, None, 0.0, error=f"budget_exceeded:{reason}")


@dataclass
class TrajectoryRecorder:
    """Writes one JSON object per line. Deterministic: same events + same clock, same bytes.

    Every record carries `state_hash` (of the progress or snapshot it describes) and
    `timestamp` (from the injected clock); decisions carry their tool calls; `milestone`
    records mark resets, level changes, and trial end.
    """

    path: Path
    clock: Callable[[], float] = time.time

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.path.open("w")

    def _write(self, record: dict[str, Any]) -> None:
        record.setdefault("timestamp", self.clock())
        self._log.write(json.dumps(record, sort_keys=True) + "\n")
        self._log.flush()

    def reset(self, observation_state: Any, progress: Mapping[str, Any]) -> None:
        self._write({"kind": "reset", "step": 0, "state": observation_state, "progress": dict(progress), "state_hash": state_hash(progress)})

    def decision(self, step: int, decision: Decision, progress: Mapping[str, Any]) -> None:
        self._write(
            {
                "kind": "decision",
                "step": step,
                "action": decision.action.key if decision.action is not None else None,
                "invalid": decision.action is None,
                "tool_calls": [self._tool_call(call) for call in decision.calls],
                "prompt_tokens": sum(c.prompt_tokens or 0 for c in decision.calls),
                "completion_tokens": sum(c.completion_tokens or 0 for c in decision.calls),
                "state_hash": state_hash(progress),
            }
        )

    def step(self, step: int, action_key: str, progress: Mapping[str, Any], frames_advanced: int = 0) -> None:
        self._write(
            {
                "kind": "step",
                "step": step,
                "action": action_key,
                "frames_advanced": frames_advanced,
                "progress": dict(progress),
                "state_hash": state_hash(progress),
            }
        )

    def milestone(self, name: str, **fields: Any) -> None:
        self._write({"kind": "milestone", "name": name, **fields})

    def close(self) -> None:
        self._log.close()

    def __enter__(self) -> TrajectoryRecorder:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @staticmethod
    def _tool_call(call: ModelCall) -> dict[str, Any]:
        return {
            "model": call.model,
            "prompt_tokens": call.prompt_tokens,
            "completion_tokens": call.completion_tokens,
            "prompt_hash": state_hash(call.messages),
            "output_hash": state_hash(call.output),
            "output": call.output,
            "error": call.error,
        }


def load_trajectory(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def replay_report(records: Sequence[Mapping[str, Any]], *, loop_state_threshold: int = 3, cycle_length: int = 2) -> dict[str, Any]:
    """Flag loops and wasted tokens in a recorded trajectory.

    Works on `TrajectoryRecorder` output and on a runner trial's `steps.jsonl`: it reads only
    `kind`, `step`, `action`/`decision.action`, `progress`, `state_hash`, and tool calls.

    Loops: a `repeated_state` (the same state hash at this many distinct steps), an
    `action_cycle` (the same (state, action) subsequence replayed), and `stagnation` (the
    longest run of steps with no progress change). Wasted tokens: tokens spent on invalid
    decisions, on decisions whose step changed nothing, and re-asking an identical prompt.
    """
    # `events` is the effective world state after each environment step, in order, carrying
    # the tokens of the decision that caused it (0 for the reset). Recorder output has separate
    # "decision" and "step" records; the runner merges them into one "decision" record with the
    # post-step progress, so both shapes feed the same list.
    events: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    pending_tokens = 0
    for record in records:
        kind = record.get("kind")
        if kind == "reset":
            events.append({"step": 0, "action": None, "tokens": 0, "state_hash": record.get("state_hash") or state_hash(record.get("progress"))})
        elif kind == "decision":
            nested = record.get("decision") or {}
            action = nested.get("action", record.get("action"))
            key = action["key"] if isinstance(action, Mapping) else action
            calls = nested.get("calls") or record.get("tool_calls") or []
            if calls:  # per-call tokens; top-level fields would double-count them
                tokens = sum((c.get("prompt_tokens") or 0) + (c.get("completion_tokens") or 0) for c in calls)
            else:
                tokens = (record.get("prompt_tokens") or 0) + (record.get("completion_tokens") or 0)
            decisions.append(
                {
                    "step": record.get("step", len(decisions)),
                    "action": key,
                    "invalid": key is None or bool(record.get("invalid")),
                    "state_hash": record.get("state_hash") or state_hash(record.get("progress")),
                    "tokens": tokens,
                    "prompt_hashes": [c.get("prompt_hash") or state_hash(c.get("messages", c)) for c in calls],
                }
            )
            if "progress" in record:  # runner shape: the step is merged into the decision record
                events.append({"step": record.get("step", len(events)), "action": key, "tokens": tokens, "state_hash": record.get("state_hash") or state_hash(record.get("progress"))})
            else:
                pending_tokens = tokens
        elif kind == "step":
            events.append({"step": record.get("step", len(events)), "action": record.get("action"), "tokens": pending_tokens, "state_hash": record.get("state_hash") or state_hash(record.get("progress"))})
            pending_tokens = 0

    loops = _find_loops(events, loop_state_threshold, cycle_length)
    wasted = _wasted_tokens(decisions, events)
    total_tokens = sum(d["tokens"] for d in decisions)
    milestones = [
        {"name": r.get("name"), "timestamp": r.get("timestamp"), "step": r.get("step")}
        for r in records
        if r.get("kind") in ("milestone", "level", "trial_end", "reset")
    ]
    flags = []
    if loops:
        flags.append("loops")
    if wasted["total"] > 0:
        flags.append("wasted_tokens")
    return {
        "records": len(records),
        "steps": len(events),
        "decisions": len(decisions),
        "invalid_decisions": sum(d["invalid"] for d in decisions),
        "tokens": {"total": total_tokens, **{k: v for k, v in wasted.items() if k not in ("total", "share")}},
        "loops": loops,
        "wasted_tokens": wasted,
        "milestones": milestones,
        "flags": flags,
    }


def _find_loops(events: list[dict[str, Any]], threshold: int, cycle_length: int) -> list[dict[str, Any]]:
    loops: list[dict[str, Any]] = []
    counts: dict[str, list[int]] = {}
    for e in events:
        counts.setdefault(e["state_hash"], []).append(e["step"])
    for hash_, at in counts.items():
        if len(at) >= threshold:
            loops.append({"type": "repeated_state", "state_hash": hash_, "visits": len(at), "steps": at})
    pairs = [(e["state_hash"], e["action"]) for e in events if e["action"]]
    seen: dict[tuple, list[int]] = {}
    for i in range(len(pairs) - cycle_length + 1):
        window = tuple(pairs[i : i + cycle_length])
        seen.setdefault(window, []).append(i)
    for window, at in seen.items():
        if len(at) >= 2:
            loops.append({"type": "action_cycle", "cycle": [f"{h}:{a}" for h, a in window], "repeats": len(at), "at_steps": at})
    stagnation, best = 0, 0
    previous = None
    for e in events:
        stagnation = stagnation + 1 if e["state_hash"] == previous else 1
        best = max(best, stagnation)
        previous = e["state_hash"]
    if best >= threshold:
        loops.append({"type": "stagnation", "longest_no_change": best})
    return loops


def _wasted_tokens(decisions: list[dict[str, Any]], events: list[dict[str, Any]]) -> dict[str, Any]:
    by_kind = {"invalid_decisions": 0, "no_change_decisions": 0, "repeated_prompts": 0}
    prompt_counts: dict[str, int] = {}
    for d in decisions:
        if d["invalid"]:
            by_kind["invalid_decisions"] += d["tokens"]
        for p in d["prompt_hashes"]:
            prompt_counts[p] = prompt_counts.get(p, 0) + 1
    by_kind["repeated_prompts"] = sum(d["tokens"] for d in decisions for p in d["prompt_hashes"] if prompt_counts[p] > 1)
    for previous, current in zip(events, events[1:]):
        if current["action"] is not None and current["state_hash"] == previous["state_hash"]:
            by_kind["no_change_decisions"] += current["tokens"]
    total = sum(by_kind.values())
    all_tokens = sum(d["tokens"] for d in decisions)
    # kinds overlap (one token can be invalid and re-asked), so the share is capped at 1
    return {**by_kind, "total": total, "share": min(1.0, total / all_tokens) if all_tokens else 0.0}


def audit_run(run_dir: Path, trial: int = 0) -> dict[str, Any]:
    """The replay report for one trial of a runner run directory."""
    records = load_trajectory(run_dir / "trials" / f"{trial:03d}" / "steps.jsonl")
    report = replay_report(records)
    outcome_path = run_dir / "trials" / f"{trial:03d}" / "outcome.json"
    if outcome_path.exists():
        outcome = json.loads(outcome_path.read_text())
        report["outcome"] = {"success": outcome["success"], "reason": outcome["reason"], "steps": outcome["steps"]}
    return report
