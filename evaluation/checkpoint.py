"""Save a trial after each decision, so one that was cut off (a crash, no network, a flat battery) can go on.

A checkpoint holds everything the next decision depends on: the environment's own save, the player's
`checkpoint()`, and the runner's counters, level and milestone grader. `log_bytes` is how long `steps.jsonl` was at that point.
A player whose `checkpoint()` returns None cannot be saved at that moment, and the runner keeps the checkpoint before it.
Records past it (a decision cut off before its checkpoint, or calls that failed while the model could not be
reached) are moved to `discarded.jsonl` on resume, so the log stays one unbroken trial and nothing is deleted.

`checkpoint.json` names the environment save it belongs to and is replaced in one move, after the save and the log are
on disk, so being killed at any moment leaves a whole checkpoint behind.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from environments.protocol import Environment


def supported(env: Environment, player: Any) -> None:
    """Raise if this environment or player cannot be checkpointed."""
    for what, thing, names in (("environment", env, ("save", "load")), ("player", player, ("checkpoint", "restore"))):
        missing = [name for name in names if not callable(getattr(thing, name, None))]
        if missing:
            raise ValueError(f"checkpoints need the {what} to have {' and '.join(missing)}, and {type(thing).__name__} does not")
    player.checkpoint()  # a player may refuse in its current setup, by raising ValueError


def save(trial_dir: Path, env: Environment, state: Mapping[str, Any]) -> None:
    folder = trial_dir / "checkpoint"
    folder.mkdir(exist_ok=True)
    name = f"{state['result']['decisions']:07d}.state"
    env.save(folder / name)  # type: ignore[attr-defined]
    for part in folder.glob(f"{name}*"):  # an environment may write more than one file per save
        _sync(part)
    draft = folder / "checkpoint.json.new"
    draft.write_text(json.dumps({**state, "environment_save": name}))
    _sync(draft)
    os.replace(draft, folder / "checkpoint.json")
    for old in folder.glob("*.state*"):
        if not old.name.startswith(name):
            old.unlink()


def load(trial_dir: Path, env: Environment) -> dict[str, Any]:
    """The last checkpoint, with the environment put back to it."""
    folder = trial_dir / "checkpoint"
    if not (folder / "checkpoint.json").is_file():
        raise FileNotFoundError(f"{trial_dir} has no checkpoint to resume from")
    state = json.loads((folder / "checkpoint.json").read_text())
    env.reset()
    env.load(folder / state["environment_save"])  # type: ignore[attr-defined]
    progress = json.loads(json.dumps(dict(env.get_progress())))
    if progress != state["progress"]:
        raise RuntimeError(f"the restored environment reports {progress}, but the checkpoint was taken at {state['progress']}")
    return state


def discard_tail(trial_dir: Path, log_bytes: int) -> dict[str, int]:
    """Move what `steps.jsonl` holds past the checkpoint to `discarded.jsonl`; returns what that tail had spent."""
    path = trial_dir / "steps.jsonl"
    with path.open("r+b") as log:
        log.seek(log_bytes)
        tail = log.read()
        with (trial_dir / "discarded.jsonl").open("ab") as kept:
            kept.write(tail)
        log.truncate(log_bytes)
    spent = {"records": 0, "model_calls": 0, "failed_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    for line in tail.splitlines():
        spent["records"] += 1
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # cut off mid-write
        for call in (record.get("decision") or {}).get("calls") or ():
            spent["model_calls"] += 1
            spent["failed_calls"] += bool(call.get("error"))
            for key in ("prompt_tokens", "completion_tokens"):
                spent[key] += call.get(key) or 0
    return spent


def _sync(path: Path) -> None:
    with path.open("rb") as file:
        os.fsync(file.fileno())
