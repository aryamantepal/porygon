"""The runner: observe, decide, step, until the goal is met or a budget runs out.

It writes a run directory that replays on its own:

    config.json                     what was run
    trials/NNN/steps.jsonl          one line per decision or auto-wait (plus the reset)
    trials/NNN/frames/NNNNNN.png    the screen the player saw
    trials/NNN/outcome.json         how the trial ended
    trials/NNN/checkpoint/          with `checkpoint`: the trial as of its last decision, to resume from
    summary.json                    per-trial outcomes and totals

Success is decided from `get_progress()`, never from the model's words.

With `auto_wait` set, the runner itself presses the adapter's wait key while the snapshot
says input is locked (`environments.roles.input_locked`), up to `auto_wait` times in a row,
instead of asking the player. Each such press is an environment step, counted in `steps`
and `auto_waits` and logged as its own `auto_wait` line; it is not a decision or a model call.

A run has one of three goal modes. A plain goal is one goal. A chain feeds the player
its next subgoal as each is met. An open-ended run (a goal plus a `Ladder`) gives the
player one goal for the whole trial and scores the ladder on the side, in the outcome
only.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agents.models import ModelCall
from agents.protocol import Decision, Player, TrialOutcome
from environments.protocol import Action, Environment, Observation, Press, RamStateSource
from environments.roles import input_locked
from evaluation import checkpoint as checkpoints
from evaluation.goals import Chain, Goal, Level
from evaluation.ladder import Ladder, Spent
from evaluation.ram_milestones import Milestone, OrderedMilestoneGrader
from evaluation.scoreboard import Scoreboard


@dataclass(frozen=True)
class Budgets:
    """Caps the runner checks before it asks for another decision.

    Each decision adds one decision and at most one environment step, so
    `max_steps` and `max_decisions` still hold when the trial ends.

    `max_model_calls`, `max_tokens`, and `max_wall_seconds` are checked at that
    same point. The decision already started is allowed to finish, and one
    decision can make several model calls (Voyager's default cap is 12, the
    harness's is 8) and spend many tokens, or run for a long time. `end_trial`
    then counts its review calls, after the trial has already stopped. A trial can therefore
    finish above those three caps: by whatever the last decision spent, plus the
    review. Steps and decisions do not.

    That is the comparison rule for equal call, token, or wall-clock budgets
    (#49). A hard stop inside `decide` would change when existing experiments
    end, so the runner does not do it. `evaluation.audit.BudgetedModel` can
    refuse a later call once a cap is already reached, and `experiments/run.py`
    does not install it.
    """

    max_steps: int  # environment steps
    max_decisions: int | None = None  # defaults to 2 * max_steps; bounds invalid outputs
    max_model_calls: int | None = None
    max_tokens: int | None = None
    max_wall_seconds: float | None = None
    # Stop the trial ("model_unavailable") after this many decisions in a row whose model calls all failed,
    # e.g. a plan's usage limit: the trial measures nothing while the model can't answer. None: never.
    max_error_streak: int | None = None

    def __post_init__(self) -> None:
        if self.max_error_streak is not None and self.max_error_streak < 1:
            raise ValueError(f"max_error_streak must be at least 1 or None, got {self.max_error_streak}")

    @property
    def decisions(self) -> int:
        return self.max_decisions if self.max_decisions is not None else 2 * self.max_steps


@dataclass
class TrialResult:
    trial: int
    success: bool
    reason: str
    steps: int = 0
    decisions: int = 0
    invalid_decisions: int = 0
    model_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_seconds: float = 0.0
    frames: int = 0  # emulator frames the steps advanced
    auto_waits: int | None = None  # with auto_wait on: steps the runner pressed wait for (None, and left out of the logs, when off)
    final_progress: Mapping[str, Any] = field(default_factory=dict)
    # Chains only; None (and left out of the logs) for a plain goal.
    levels_reached: int | None = None  # levels met, in order
    levels: list[dict[str, Any]] | None = None  # per level: task_id, met, steps, decisions, model_calls, tokens, reason
    # What the trial's milestones came to: the scoreboard's report (evaluation/scoreboard.py) in an open-ended run,
    # else RAM-milestone grading (evaluation/ram_milestones.py) when the caller passes milestones and the
    # environment exposes `ram_state`; None (and left out of the logs) otherwise.
    milestones: dict[str, Any] | None = None
    coverage: dict[str, int] | None = None  # open-ended runs only: distinct maps and tiles visited


def run(
    *,
    run_dir: Path,
    env: Environment,
    player: Player,
    goal: Goal | Chain,
    budgets: Budgets,
    trials: int = 1,
    config: Mapping[str, Any] | None = None,
    milestones: Sequence[Milestone] | Ladder | None = None,
    checkpoint: bool = False,
    resume: bool = False,
    auto_wait: int = 0,
) -> list[TrialResult]:
    """Run `trials` trials from the environment's reset state and log them.

    `config` carries what only the caller knows (environment, initial state,
    model id, observation mode); the runner adds the rest.

    A `Chain` is one trial of several goals in order. The runner moves to the next
    level when the current one's success holds in `get_progress()`, tells the player
    through `next_goal` (or `start_trial` if it has none), and stops at the first
    level whose step budget runs out. Budgets other than a level's own are the
    trial's. A trial succeeds when every level is met.

    `auto_wait` (0: off) is the most consecutive wait presses the runner makes for the
    player while input is locked; past it, the player decides until the lock ends.

    `milestones` (evaluation/ram_milestones.py) are graded in order from the adapter's
    `ram_state()` after every step, when the environment exposes one; the report lands
    in the trial's outcome and the met milestones in its logs. None grades nothing.

    A `Ladder` there makes the run open-ended. The player gets the goal's text from
    `start_trial` and nothing after it. The ladder is scored from `get_progress()` at the
    reset and after every step (evaluation/scoreboard.py), and reaches only the logs. A
    chain tells the player its subgoals, so a chain with a ladder is refused.

    `checkpoint` saves the trial after a decision (evaluation/checkpoint.py), except from one whose
    model calls all failed until a call succeeds, and except while the player says it cannot be saved
    (its `checkpoint` returns None): the last checkpoint then stays. `resume` goes on from it in an existing `run_dir`,
    with a chain's level and the milestone grader or scoreboard as they were. Everything but the budgets and the code
    must be what the run started with; the log's `resume` record says which of those it went on with.
    Both take one trial.
    """
    chain = goal if isinstance(goal, Chain) else None
    ladder = milestones if isinstance(milestones, Ladder) else None
    if chain and ladder:
        raise ValueError(f"{chain.task_id!r} is a chain, which tells the player each subgoal; an open-ended run takes one goal")
    scored: dict[str, Any] = {}
    if ladder:
        scored = {"goal_mode": "open_ended", "milestones": ladder.to_list()}
    elif milestones:
        scored = {"milestones": [m.name for m in milestones]}
    task_id = chain.task_id if chain else goal.task_id
    if checkpoint or resume:
        if trials != 1:
            raise ValueError("checkpoints cover one trial")
        checkpoints.supported(env, player)
    recorded = {
        **(config or {}),
        "task_id": task_id,
        "goal": chain.to_dict() if chain else {"text": goal.text, "success": dict(goal.success)},
        "agent": player.name,
        "mechanisms": dict(player.mechanisms()),
        "action_space": [asdict(action) for action in env.legal_actions()],
        "budgets": asdict(budgets),
        "trials": trials,
        **scored,
        **({"checkpoint": True} if checkpoint or resume else {}),
        **({"auto_wait": auto_wait} if auto_wait else {}),
    }
    if resume:
        _check_same_run(run_dir, recorded)
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        _write_json(run_dir / "config.json", recorded)
    results = []
    for index in range(trials):
        trial_dir = run_dir / "trials" / f"{index:03d}"
        result = _run_trial(trial_dir, index, env, player, goal, budgets, milestones, checkpoint=checkpoint or resume, resume=recorded if resume else None, auto_wait=auto_wait)
        results.append(result)
    _write_json(run_dir / "audit.json", {"trials": {f"{r.trial:03d}": _audit_trial(run_dir, r.trial) for r in results}})
    _write_json(
        run_dir / "summary.json",
        {
            "successes": sum(r.success for r in results),
            "to_goal": _to_goal(results),
            "trials": len(results),
            "results": [_as_dict(r) for r in results],
            **(_chain_summary(chain, results) if chain else {}),
        },
    )
    return results


@dataclass(frozen=True)
class _Spent:
    """What a trial has used so far, so a level can be charged the difference."""

    steps: int
    decisions: int
    model_calls: int
    tokens: int

    @classmethod
    def of(cls, result: TrialResult) -> _Spent:
        return cls(result.steps, result.decisions, result.model_calls, result.prompt_tokens + result.completion_tokens)

    def since(self, start: _Spent) -> _Spent:
        return _Spent(self.steps - start.steps, self.decisions - start.decisions, self.model_calls - start.model_calls, self.tokens - start.tokens)


def _run_trial(
    trial_dir: Path,
    index: int,
    env: Environment,
    player: Player,
    goal: Goal | Chain,
    budgets: Budgets,
    milestones: Sequence[Milestone] | Ladder | None = None,
    *,
    checkpoint: bool = False,
    resume: Mapping[str, Any] | None = None,  # the run config this process was started with
    auto_wait: int = 0,
) -> TrialResult:
    (trial_dir / "frames").mkdir(parents=True, exist_ok=resume is not None)
    chain = goal if isinstance(goal, Chain) else None
    levels = chain.levels if chain else (Level(goal),)
    result = TrialResult(trial=index, success=False, reason="", levels_reached=0 if chain else None, levels=[] if chain else None, auto_waits=0 if auto_wait else None)
    scoreboard = Scoreboard(milestones) if isinstance(milestones, Ladder) else None
    grader = OrderedMilestoneGrader(milestones) if milestones and not scoreboard and isinstance(env, RamStateSource) else None
    started = time.perf_counter()
    saved = discarded = None
    if resume is not None:
        saved = checkpoints.load(trial_dir, env)
        discarded = checkpoints.discard_tail(trial_dir, saved["log_bytes"])
        result = TrialResult(**saved["result"])
        started -= saved["elapsed"]
    current, level_start, error_streak = 0, _Spent.of(result), 0
    with (trial_dir / "steps.jsonl").open("w" if saved is None else "a") as log:

        def write(record: dict[str, Any]) -> None:
            log.write(json.dumps(record) + "\n")
            log.flush()

        def grade() -> None:
            """Feed the scoreboard or the RAM-state grader, if any, and log each milestone as it is first met."""
            if scoreboard is not None:
                spent = Spent(result.steps, result.model_calls, result.prompt_tokens + result.completion_tokens)
                for name in scoreboard.observe(progress, spent):
                    write({"kind": "milestone", "event": "met", "name": name, "step": spent.presses, "model_calls": spent.calls, "tokens": spent.tokens})
            if grader is None:
                return
            for name in grader.observe(env.ram_state()).newly_met:  # type: ignore[attr-defined]
                write({"kind": "milestone", "event": "met", "name": name, "step": result.steps})

        def begin(carried: str | None = None) -> None:
            if chain:
                record: dict[str, Any] = {"kind": "level", "event": "start", "level": current, "task_id": levels[current].goal.task_id, "text": levels[current].goal.text, "step": result.steps, "progress": dict(progress)}
                if carried:
                    record["carried_by"] = carried
                    if carried == "start_trial":
                        record["warning"] = "player has no next_goal: start_trial wiped its per-trial state, so nothing carried between levels"
                write(record)

        def close(met: bool, why: str) -> None:
            if chain:
                spent = _Spent.of(result).since(level_start)
                row = {"task_id": levels[current].goal.task_id, "met": met, "reason": why, "start_step": level_start.steps, "steps": spent.steps, "decisions": spent.decisions, "model_calls": spent.model_calls, "tokens": spent.tokens}
                result.levels.append(row)
                if met:
                    result.levels_reached += 1
                    write({"kind": "level", "event": "met", "level": current, **{k: row[k] for k in ("task_id", "steps", "model_calls")}, "step": result.steps, "progress": dict(progress)})

        def keep() -> None:
            """Checkpoint the trial as it stands, with the log on disk first, unless the player cannot be saved now or the model is not answering."""
            if not checkpoint or error_streak:
                return
            player_state = player.checkpoint(observation)  # type: ignore[attr-defined]
            if player_state is None:
                return
            os.fsync(log.fileno())
            state = {
                "log_bytes": os.fstat(log.fileno()).st_size,
                "elapsed": time.perf_counter() - started,
                "result": asdict(result),
                "progress": dict(progress),
                "current": current,
                "level_start": asdict(level_start),
                "player": player_state,
                "grader": grader.checkpoint() if grader else None,
                "scoreboard": scoreboard.checkpoint() if scoreboard else None,
            }
            checkpoints.save(trial_dir, env, state)

        if saved is None:
            observation = env.reset()
            player.start_trial(levels[0].goal.text)
            progress = env.get_progress()
            write({"kind": "reset", "step": 0, "observation": _observation(trial_dir, 0, observation), "progress": dict(progress)})
            grade()
            begin()
            keep()
        else:
            if (grader is None) != (saved["grader"] is None) or (scoreboard is None) != (saved.get("scoreboard") is None):
                raise ValueError("the checkpoint and this run disagree on whether milestones are graded")
            observation = env.observe()
            player.restore(saved["player"])  # type: ignore[attr-defined]
            progress = env.get_progress()
            current, level_start = saved["current"], _Spent(**saved["level_start"])
            if grader:
                grader.restore(saved["grader"])
            if scoreboard:
                scoreboard.restore(saved["scoreboard"])
            write({"kind": "resume", "step": result.steps, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "discarded": discarded, "budgets": asdict(budgets), "code": resume.get("code")})

        waits_in_row = 0
        while True:
            level = levels[current]
            if level.goal.is_met(progress):
                close(True, "goal_met")
                if current == len(levels) - 1:
                    reason = "goal_met"
                    break
                current += 1
                level_start = _Spent.of(result)
                carried = _carry(player, levels[current].goal.text)
                begin(carried)
                continue  # the next level may already hold in the same progress
            reason = _stop_reason(level, result, budgets, time.perf_counter() - started, _Spent.of(result).since(level_start))
            if not reason and budgets.max_error_streak is not None and error_streak >= budgets.max_error_streak:
                reason = "model_unavailable"
            if reason:
                close(False, reason)
                break
            wait = _wait_action(observation, env.legal_actions()) if auto_wait else None
            if wait is None:
                waits_in_row = 0
            elif waits_in_row < auto_wait:
                waits_in_row += 1
                step = env.step(wait)
                result.steps += 1
                result.auto_waits = (result.auto_waits or 0) + 1
                result.frames += step.frames_advanced
                observation = step.observation
                progress = env.get_progress()
                grade()
                write(
                    {
                        "kind": "auto_wait",
                        "step": result.steps,
                        "expansion": [asdict(wait)],
                        "frames_advanced": step.frames_advanced,
                        "step_seconds": step.wall_seconds,
                        "observation": _observation(trial_dir, result.steps, observation),
                        "progress": dict(progress),
                        "goal_met": level.goal.is_met(progress),
                    }
                )
                keep()
                continue
            decision_started = time.perf_counter()
            decision = player.decide(observation, env.legal_actions())
            decision_seconds = time.perf_counter() - decision_started
            result.decisions += 1
            _count_calls(result, decision.calls)
            if decision.calls:  # a decision with no model call (a tool or skill still pressing) leaves the streak as it was
                error_streak = error_streak + 1 if all(call.error for call in decision.calls) else 0
            record: dict[str, Any] = {
                "kind": "decision",
                "step": result.steps,
                "decision": _decision(decision),
                "decision_seconds": decision_seconds,
            }
            if decision.action is None:
                result.invalid_decisions += 1
                record["invalid"] = True
                write(record)
                keep()
                continue
            step = env.step(decision.action)
            result.steps += 1
            result.frames += step.frames_advanced
            observation = step.observation
            progress = env.get_progress()
            grade()
            record.update(
                {
                    "step": result.steps,
                    "expansion": [asdict(decision.action)],
                    "frames_advanced": step.frames_advanced,
                    "step_seconds": step.wall_seconds,
                    **({"step_info": dict(step.info)} if step.info else {}),
                    "observation": _observation(trial_dir, result.steps, observation),
                    "progress": dict(progress),
                    "goal_met": level.goal.is_met(progress),
                }
            )
            write(record)
            keep()

        result.success = reason == "goal_met"
        result.reason = reason
        result.final_progress = dict(progress)
        if scoreboard is not None:
            result.milestones = scoreboard.report()
            result.coverage = scoreboard.coverage.report()
        elif grader is not None:
            result.milestones = grader.report().to_dict()
        review = player.end_trial(TrialOutcome(result.success, reason, result.steps))
        _count_calls(result, review.calls)
        result.wall_seconds = time.perf_counter() - started
        write(
            {
                "kind": "trial_end",
                "success": result.success,
                "reason": reason,
                "review": {
                    "trace": dict(review.trace) if review.trace is not None else None,
                    "calls": [asdict(call) for call in review.calls],
                },
            }
        )
    _write_json(trial_dir / "outcome.json", _as_dict(result))
    return result


def _check_same_run(run_dir: Path, recorded: Mapping[str, Any]) -> None:
    """Refuse to resume a run as a different one. Budgets and code may change; the log's `resume` record names them."""
    started_as = json.loads((run_dir / "config.json").read_text())
    now = json.loads(json.dumps(recorded))
    free = {"budgets", "code", "config_file"}
    changed = sorted(key for key in (started_as.keys() | now.keys()) - free if started_as.get(key) != now.get(key))
    if changed:
        raise ValueError(f"{run_dir} was started with a different {', '.join(changed)}, so this would not be the same run")


def _carry(player: Player, goal: str) -> str:
    """Give the player the next level's goal. `next_goal` keeps its state; `start_trial` is the fallback and wipes it."""
    next_goal = getattr(player, "next_goal", None)
    if next_goal is not None:
        next_goal(goal)
        return "next_goal"
    player.start_trial(goal)
    return "start_trial"


def _wait_action(observation: Observation, legal_actions: Sequence[Action]) -> Action | None:
    """The adapter's wait action, when the snapshot says input is locked and the adapter has one."""
    state = observation.state
    if not input_locked(state):
        return None
    key = (state.get("controls") or {}).get("wait")
    return next((a for a in legal_actions if isinstance(a, Press) and a.key == key), None) if key else None


def _stop_reason(level: Level, result: TrialResult, budgets: Budgets, elapsed: float, spent: _Spent) -> str:
    if result.steps >= budgets.max_steps:
        return "max_steps"
    if result.decisions >= budgets.decisions:
        return "max_decisions"
    if level.max_steps is not None:
        if spent.steps >= level.max_steps:
            return "level_max_steps"
        if spent.decisions >= 2 * level.max_steps:
            return "level_max_decisions"
    if budgets.max_model_calls is not None and result.model_calls >= budgets.max_model_calls:
        return "max_model_calls"
    tokens = result.prompt_tokens + result.completion_tokens
    if budgets.max_tokens is not None and tokens >= budgets.max_tokens:
        return "max_tokens"
    if budgets.max_wall_seconds is not None and elapsed >= budgets.max_wall_seconds:
        return "max_wall_seconds"
    return ""


def _count_calls(result: TrialResult, calls: Sequence[ModelCall]) -> None:
    result.model_calls += len(calls)
    result.prompt_tokens += sum(call.prompt_tokens or 0 for call in calls)
    result.completion_tokens += sum(call.completion_tokens or 0 for call in calls)


def _observation(trial_dir: Path, step: int, observation: Observation) -> dict[str, Any]:
    frame = None
    if observation.frame is not None:
        frame = f"frames/{step:06d}.png"
        (trial_dir / frame).write_bytes(observation.frame.to_png())
    return {
        "mode": observation.mode.value,
        "frame_count": observation.frame_count,
        "frame": frame,
        "state": observation.state,
    }


def _decision(decision: Decision) -> dict[str, Any]:
    return {
        "action": asdict(decision.action) if decision.action is not None else None,
        "trace": dict(decision.trace) if decision.trace is not None else None,
        "calls": [asdict(call) for call in decision.calls],
    }


def _as_dict(result: TrialResult) -> dict[str, Any]:
    """The result as logged. The chain fields appear only for a chain, so a plain goal's logs keep their shape."""
    data = asdict(result)
    if result.levels is None:
        del data["levels"], data["levels_reached"]
    for name in ("milestones", "coverage", "auto_waits"):
        if data[name] is None:
            del data[name]
    return data


def _audit_trial(run_dir: Path, trial: int) -> dict[str, Any]:
    """The offline replay report (evaluation/audit.py) for one trial's logged steps."""
    from evaluation.audit import audit_run  # lazy: audit imports Budgets from here

    return audit_run(run_dir, trial)


def _chain_summary(chain: Chain, results: Sequence[TrialResult]) -> dict[str, Any]:
    reached = [r.levels_reached or 0 for r in results]
    return {
        "levels_total": len(chain.levels),
        "levels_reached_mean": statistics.mean(reached) if reached else None,
        "level_successes": [sum(bool(r.levels and len(r.levels) > i and r.levels[i]["met"]) for r in results) for i in range(len(chain.levels))],
    }


def _to_goal(results: Sequence[TrialResult]) -> dict[str, float | None]:
    """Median cost of reaching the goal, over successful trials only, so a fast failure never looks efficient."""
    won = [r for r in results if r.success]

    def median(values: list[int]) -> float | None:
        return statistics.median(values) if values else None

    return {
        "presses": median([r.steps for r in won]),
        "frames": median([r.frames for r in won]),
        "model_calls": median([r.model_calls for r in won]),
        "tokens": median([r.prompt_tokens + r.completion_tokens for r in won]),
        "wall_seconds": median([r.wall_seconds for r in won]),
    }


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
