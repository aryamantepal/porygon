"""Offline replay report for a recorded run: flag loops and wasted tokens, no emulator, no model.

    uv run python -m experiments.audit_replay runs/gridworld-7b-v2-react            # trial 0
    uv run python -m experiments.audit_replay runs/gridworld-7b-v2-react --trial 2 --json
    uv run python -m experiments.audit_replay trajectory.jsonl --raw               # a TrajectoryRecorder file

Exit code is 1 when `--fail-on` (default `any`) matches a flag in the report, so a sweep can
gate on it. The report itself is printed as JSON unless `--pretty` is given.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.audit import audit_run, load_trajectory, replay_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="a run directory, or a trajectory .jsonl with --raw")
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--raw", action="store_true", help="source is a TrajectoryRecorder JSONL file, not a run directory")
    parser.add_argument("--json", action="store_true", help="print the report as one JSON object")
    parser.add_argument("--pretty", action="store_true", help="print the report indented")
    parser.add_argument("--fail-on", choices=("any", "loops", "wasted_tokens", "none"), default="any")
    args = parser.parse_args()

    report = replay_report(load_trajectory(args.source)) if args.raw else audit_run(args.source, args.trial)
    indent = 2 if args.pretty else None
    print(json.dumps(report, indent=indent))
    if args.fail_on != "none" and set(report["flags"]) & ({"loops", "wasted_tokens"} if args.fail_on == "any" else {args.fail_on}):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
