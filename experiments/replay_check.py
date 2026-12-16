"""Replay a recorded trajectory's actions and check that `get_progress()` matches at every step.

    python -m experiments.replay_check <trajectory.jsonl> [--rom roms/firered.gba] [--state saves/start.state]
                                       [--hold-frames 8] [--release-frames 16] [--limit N]

A snapshot fix must change what the adapter reports, never what the game does.
Replaying a trajectory recorded before the fix and comparing `get_progress()`
(which reads game memory directly, not the snapshot) shows whether the fix
changed the game's course: the actions are the same presses, so the progress
sequence must be identical. Exits 1 on the first step that differs.

`--save-at STEP=PATH` writes the state after that step, a way to find a state
at a given step of a trajectory (repeatable).

Frame export (#60): `--frames-dir DIR` writes the screen before each step as
DIR/NNNNNN.png, and `--pairs OUT.jsonl` writes one record per step with that
frame, the structured snapshot, the legal actions, the presses, and
`get_progress()` after them. Restore is byte-identical, so this turns any
trajectory, including one recorded in structured mode, into screen-to-action
pairs. The trajectory is either the play log (one `action` per line) or a
runner's `trials/NNN/steps.jsonl` (each decision's `expansion`); for the latter
`--state` defaults to the run's own initial state.

After the last step, `--frames-dir` also writes the final screen, numbered one
past that step, so DIR holds the screen after every step as well as before it.
`evaluation.replay_export --replay-frames DIR` builds a structured-mode run's
replay bundle from those frames (#78).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from environments.pokemon_firered import ADAPTER_VERSION, FireRedConfig, FireRedEnv
from environments.protocol import ObservationMode, Press
from evaluation.goals import matches


def steps(lines: Iterable[str]) -> Iterator[tuple[int, list[Press], dict]]:
    """(step, presses, recorded progress) for each step of a play log or a runner trial's steps.jsonl."""
    for line in lines:
        record = json.loads(line)
        if "expansion" in record:  # runner: a decision expands to one or more presses
            yield record["step"], [Press(**press) for press in record["expansion"]], record["progress"]
        elif "action" in record and "kind" not in record:  # play log: one button per line
            yield record["step"], [Press(record["action"])], record["progress"]


def replay(env: FireRedEnv, records: Iterable[tuple[int, list[Press], dict]], *, limit: int | None = None,
           saves: dict[int, Path] | None = None, frames_dir: Path | None = None, pairs=None) -> int:
    """Replay `records` from `env`'s initial state; exits on the first progress mismatch. Returns steps checked."""
    env.reset()
    checked = 0
    last_step = 0
    for step, presses, recorded in records:
        if limit is not None and step >= limit:
            break
        before = env.observe()
        frame = None
        if frames_dir is not None and before.frame is not None:
            frame = frames_dir / f"{step:06d}.png"
            frame.write_bytes(before.frame.to_png())
        legal = [press.key for press in env.legal_actions()] if pairs is not None else None
        for press in presses:
            env.step(press)
        progress = dict(env.get_progress())
        # keys added to progress after the trajectory was recorded (adapter 11's `events`, adapter 17's two new ones in it, adapter 21's levels, Pokédex counts and three more) can't differ from it
        if not matches(recorded, progress):
            raise SystemExit(f"step {step} ({[p.key for p in presses]}): progress {progress} != recorded {recorded}")
        if pairs is not None:
            pairs.write(json.dumps({
                "step": step, "frame": str(frame) if frame else None, "state": before.state, "legal_actions": legal,
                "presses": [{"key": p.key, "hold_frames": p.hold_frames} for p in presses], "progress": progress,
            }) + "\n")
        if saves and step in saves:
            env.save(saves[step])
        checked += 1
        last_step = step
    if frames_dir is not None and checked:
        # The screen after the last step, numbered as the screen before the next one, so every step's result has a frame.
        after = env.observe()
        if after.frame is not None:
            (frames_dir / f"{last_step + 1:06d}.png").write_bytes(after.frame.to_png())
    return checked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--rom", type=Path, default=Path("roms/firered.gba"))
    parser.add_argument("--state", type=Path, help="default: the run's initial state for a runner trial, else saves/start.state")
    parser.add_argument("--hold-frames", type=int, default=8)
    parser.add_argument("--release-frames", type=int, default=16)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--save-at", action="append", default=[], metavar="STEP=PATH")
    parser.add_argument("--frames-dir", type=Path)
    parser.add_argument("--pairs", type=Path)
    args = parser.parse_args()

    state = args.state
    run_config = args.trajectory.parent.parent.parent / "config.json"  # runs/<run>/trials/NNN/steps.jsonl
    environment = json.loads(run_config.read_text())["environment"] if run_config.is_file() else {}  # the run's own options, so `state` matches what the player saw
    if state is None:
        state = Path(environment.get("state", "saves/start.state"))
    exporting = args.frames_dir is not None or args.pairs is not None
    mode = ObservationMode.BOTH if exporting else ObservationMode.STRUCTURED
    saves = {int(step): Path(path) for step, path in (item.split("=", 1) for item in args.save_at)}
    env = FireRedEnv(FireRedConfig(
        args.rom, state, mode, hold_frames=args.hold_frames, release_frames=args.release_frames,
        door_kinds=environment.get("door_kinds", False), item_notes=environment.get("item_notes", False), events=environment.get("events", True),
        wait_for_input=environment.get("wait_for_input", False),
    ))
    if args.frames_dir is not None:
        args.frames_dir.mkdir(parents=True, exist_ok=True)
    pairs = args.pairs.open("w") if args.pairs is not None else None
    try:
        with args.trajectory.open() as log:
            checked = replay(env, steps(log), limit=args.limit, saves=saves, frames_dir=args.frames_dir, pairs=pairs)
    finally:
        if pairs is not None:
            pairs.close()
    print(f"adapter {ADAPTER_VERSION}: {checked} steps, get_progress() identical at every step")


if __name__ == "__main__":
    main()
