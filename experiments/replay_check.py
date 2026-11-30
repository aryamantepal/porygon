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
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from environments.pokemon_firered import ADAPTER_VERSION, FireRedConfig, FireRedEnv
from environments.protocol import ObservationMode, Press


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--rom", type=Path, default=Path("roms/firered.gba"))
    parser.add_argument("--state", type=Path, default=Path("saves/start.state"))
    parser.add_argument("--hold-frames", type=int, default=8)
    parser.add_argument("--release-frames", type=int, default=16)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--save-at", action="append", default=[], metavar="STEP=PATH")
    args = parser.parse_args()

    saves = {int(step): Path(path) for step, path in (item.split("=", 1) for item in args.save_at)}
    config = FireRedConfig(args.rom, args.state, ObservationMode.STRUCTURED, hold_frames=args.hold_frames, release_frames=args.release_frames)
    env = FireRedEnv(config)
    env.reset()
    checked = 0
    with args.trajectory.open() as log:
        for line in log:
            record = json.loads(line)
            if args.limit is not None and record["step"] >= args.limit:
                break
            env.step(Press(record["action"]))
            progress = dict(env.get_progress())
            if progress != record["progress"]:
                raise SystemExit(f"step {record['step']} ({record['action']}): progress {progress} != recorded {record['progress']}")
            if record["step"] in saves:
                env.save(saves[record["step"]])
            checked += 1
    print(f"adapter {ADAPTER_VERSION}: {checked} steps, get_progress() identical at every step")


if __name__ == "__main__":
    main()
