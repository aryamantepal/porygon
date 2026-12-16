"""Compare runs: one table row per run directory, read only from what the runner wrote.

    uv run python -m evaluation.results runs/ladder1-*
    uv run python -m evaluation.results runs/ladder1-* --json

A chain run (a goal with levels) adds two columns: the mean number of levels
reached out of the total (`2.3/4`), and how many trials met each level (`3/2/0/0`).
Success counts come from each trial's outcome. Efficiency is reported over
successful trials only (presses, frames, model calls, and tokens to the goal),
so a fast failure never looks efficient. Decision latency is the median over
every decision in the run. To rank runs that all fail, see docs/ladder.md.

An open-ended run (one goal, milestones hidden from the player) adds the goal mode, the mean number of
milestones reached out of the total, and the highest one any trial reached with the step and model call that
first reached it. The goal mode keeps it apart from a chain, whose levels the player was told one by one, and
names the knowledge level of a run that was given a backbone.
`--json` has every milestone's first reach (median step, model calls, and tokens over the trials that reached
it) and the map coverage.

`--scaffolding` adds a column that summarizes the run's `scaffolding` block (state, tools, memory,
feedback, knowledge, who chooses the presses; see the README), so a table only compares rows that had
the same support. Runs from before the block existed show `-`. Its `goal` part is `open_ended`, `chained`,
or `single`, and is left out for runs from before it was recorded.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def summarize(run_dir: Path) -> dict[str, Any]:
    config = json.loads((run_dir / "config.json").read_text())
    trials = sorted((run_dir / "trials").glob("*/outcome.json"))
    outcomes = [json.loads(path.read_text()) for path in trials]
    frames, latencies = [], []
    for path in trials:
        total = 0
        with (path.parent / "steps.jsonl").open() as log:  # line by line: a full-game log runs to hundreds of MB
            for line in log:
                record = json.loads(line)
                if record["kind"] == "decision":
                    total += record.get("frames_advanced", 0)
                    latencies.append(record["decision_seconds"])
        frames.append(total)
    won = [(o, f) for o, f in zip(outcomes, frames) if o["success"]]
    switches = [name for name, on in config.get("mechanisms", {}).items() if on]

    def median(values):
        return statistics.median(values) if values else None

    row = {
        "run": run_dir.name,
        "task": config.get("task_id"),
        "agent": config.get("agent"),
        "model": (config.get("model") or {}).get("id"),
        "on": switches,
        "successes": len(won),
        "trials": len(outcomes),
        "presses_to_goal": median([o["steps"] for o, _ in won]),
        "frames_to_goal": median([f for _, f in won]),
        "calls_to_goal": median([o["model_calls"] for o, _ in won]),
        "tokens_to_goal": median([o["prompt_tokens"] + o["completion_tokens"] for o, _ in won]),
        "invalid_decisions": sum(o["invalid_decisions"] for o in outcomes),
        "model_calls": sum(o["model_calls"] for o in outcomes),
        "decision_seconds": median(latencies),
        "dirty_code": (config.get("code") or {}).get("dirty"),
    }
    if config.get("scaffolding"):  # runs from before the block existed keep their old row shape
        row["scaffolding"] = config["scaffolding"]
    chain = (config.get("goal") or {}).get("chain")
    if chain:
        reached = [o.get("levels_reached", 0) for o in outcomes]
        row["levels_total"] = len(chain)
        row["levels_reached_mean"] = sum(reached) / len(reached) if reached else None
        row["goal_mode"] = "chained"
        row["level_successes"] = [sum(bool(o.get("levels") and len(o["levels"]) > i and o["levels"][i]["met"]) for o in outcomes) for i in range(len(chain))]
    if config.get("goal_mode") == "open_ended":
        row.update(_open_ended(config["milestones"], outcomes, median))
    return row


def _open_ended(milestones: list[dict[str, Any]], outcomes: list[dict[str, Any]], median) -> dict[str, Any]:
    """What the hidden ladder says about a run: how far its trials got, and when each milestone first came."""
    ids = [m["id"] for m in milestones]
    reports = [o["milestones"] for o in outcomes]
    first = {}
    for key in ids:
        hits = [r["first_reached"][key] for r in reports if key in r["first_reached"]]
        first[key] = {"trials": len(hits), **{axis: median([hit[axis] for hit in hits]) for axis in ("step", "model_calls", "tokens")}}
    reached = [key for key in ids if first[key]["trials"]]
    return {
        "goal_mode": "open_ended",
        "milestones_total": len(ids),
        "milestones_reached_mean": sum(r["reached"] for r in reports) / len(reports) if reports else None,
        "highest_milestone": reached[-1] if reached else None,
        "first_reached": first,
        "coverage_mean": {key: statistics.mean(o["coverage"][key] for o in outcomes) for key in ("maps", "tiles")} if outcomes else None,
    }


def scaffolding_summary(block: dict[str, Any] | None) -> str:
    """One cell for a `scaffolding` block: `goal open_ended; structured+memory; tools navigator,specialists; memory -; feedback goal_status; knowledge manual; presses code`."""
    if not block:
        return "-"
    state = block["state"]
    feedback = [*(["human"] if block["feedback"]["human"] else []), *block["feedback"]["automated"]]
    fine_tuning = "" if block["fine_tuning"] == "none" else f"; fine-tuned {block['fine_tuning']}"
    goal = f"goal {block['goal']}; " if "goal" in block else ""
    return (
        f"{goal}{state['mode']}{'+memory' if state['privileged_memory'] else ''}; tools {','.join(block['tools']) or '-'}; "
        f"memory {','.join(block['memory']) or '-'}; feedback {','.join(feedback) or '-'}; knowledge {block['knowledge']}; presses {block['action_source']}{fine_tuning}"
    )


def table(rows: list[dict[str, Any]], *, scaffolding: bool = False) -> str:
    columns = [
        ("run", "run"), ("success", None), ("presses", "presses_to_goal"), ("frames", "frames_to_goal"),
        ("calls", "calls_to_goal"), ("tokens", "tokens_to_goal"), ("invalid", "invalid_decisions"),
        ("all calls", "model_calls"), ("s/decision", "decision_seconds"),
    ]

    def cell(row, key):
        if key is None:
            return f"{row['successes']}/{row['trials']}"
        if key == "levels":
            return f"{row['levels_reached_mean']:.1f}/{row['levels_total']}" if "levels_total" in row and row["levels_reached_mean"] is not None else "-"
        if key == "scaffolding":
            return scaffolding_summary(row.get("scaffolding"))
        if key == "goal_mode":
            level = (row.get("scaffolding") or {}).get("knowledge", "none")
            return row.get("goal_mode", "single").replace("_", "-") + (f", {level} knowledge" if level != "none" else "")
        if key == "milestones":
            return f"{row['milestones_reached_mean']:.1f}/{row['milestones_total']}" if row.get("milestones_reached_mean") is not None else "-"
        if key == "highest":
            if not row.get("highest_milestone"):
                return "-"
            at = row["first_reached"][row["highest_milestone"]]
            return f"{row['highest_milestone']} (step {at['step']:.0f}, call {at['model_calls']:.0f})"
        if key == "per_level":
            return "/".join(map(str, row["level_successes"])) if "levels_total" in row else "-"
        value = row[key]
        if value is None:
            return "-"
        if isinstance(value, float) and not value.is_integer():
            return f"{value:.1f}"
        return str(int(value)) if isinstance(value, float) else str(value)

    if any("milestones_total" in row for row in rows):
        columns += [("goal", "goal_mode"), ("milestones", "milestones"), ("highest milestone", "highest")]
    if any("levels_total" in row for row in rows):
        columns += [("levels", "levels"), ("per level", "per_level")]
    if scaffolding:
        columns.append(("scaffolding", "scaffolding"))
    lines = ["| " + " | ".join(name for name, _ in columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(row, key) for _, key in columns) + " |" for row in rows]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--scaffolding", action="store_true", help="add a column summarizing each run's scaffolding block")
    args = parser.parse_args()
    runs = sorted(set(args.runs), key=lambda path: path.name)
    rows = [summarize(path) for path in runs if (path / "summary.json").exists()]
    print(json.dumps(rows, indent=2) if args.json else table(rows, scaffolding=args.scaffolding))


if __name__ == "__main__":
    main()
