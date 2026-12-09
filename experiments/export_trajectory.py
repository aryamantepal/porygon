"""Turn a play trajectory into training records.

    python -m experiments.export_trajectory runs/claude-play/<session>/trajectory.jsonl [--out PATH] [--exclude FIRST-LAST ...]

Each record is one decision: the snapshot the player saw, the legal actions,
the action taken, and `get_progress()` after it. Paging through dialogue (A
presses, with any WAITs between them) becomes one record whose `count` is the
number of A presses; `steps` gives the first and last trajectory step a record
covers. The output defaults to export.jsonl beside the trajectory, under
runs/, which stays out of git.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from functools import cache
from pathlib import Path
from typing import Any

from experiments.run import make_environment

PAGING = {"A", "WAIT"}  # in dialogue, A turns the page and WAIT lets the text print


@cache
def legal_keys(config: str) -> tuple[str, ...]:
    """The legal actions of the environment a config builds. FireRed's are the same in every state."""
    spec = json.loads(Path(config).read_text())
    return tuple(action.key for action in make_environment(spec["environment"]).legal_actions())


def record(steps: list[dict[str, Any]], action: str, count: int) -> dict[str, Any]:
    first, last = steps[0], steps[-1]
    legal = first.get("legal_actions") or list(legal_keys(first["config"]))
    return {"steps": [first["step"], last["step"]], "count": count, "snapshot": first["before"], "legal_actions": legal, "action": action, "progress_after": last["progress"]}


def export(steps: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """One record per step, except that a run of paging presses through dialogue is one record."""
    paging: list[dict[str, Any]] = []

    def close() -> Iterator[dict[str, Any]]:
        presses = sum(step["action"] == "A" for step in paging)
        if presses:
            yield record(paging, "A", presses)
        else:  # only WAITs: nothing was paged, so each stays a decision of its own
            yield from (record([step], step["action"], 1) for step in paging)
        paging.clear()

    for step in steps:
        if paging and step["step"] != paging[-1]["step"] + 1:  # a gap left by --exclude ends the run
            yield from close()
        if step["before"]["context"] == "dialogue" and step["action"] in PAGING:
            paging.append(step)
            continue
        yield from close()
        yield record([step], step["action"], 1)
    yield from close()


def span(text: str) -> tuple[int, int]:
    first, _, last = text.partition("-")
    return int(first), int(last or first)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--out", type=Path, help="where to write the records (default: export.jsonl beside the trajectory)")
    parser.add_argument("--exclude", type=span, action="append", default=[], metavar="FIRST-LAST", help="leave out these trajectory steps, both ends included; may repeat")
    args = parser.parse_args()

    out = args.out or args.trajectory.with_name("export.jsonl")
    contexts: Counter[str] = Counter()
    covered = 0
    with args.trajectory.open() as source, out.open("w") as sink:
        steps = (json.loads(line) for line in source)
        for item in export(step for step in steps if not any(first <= step["step"] <= last for first, last in args.exclude)):
            sink.write(json.dumps(item) + "\n")
            contexts[item["snapshot"]["context"]] += 1
            covered += item["steps"][1] - item["steps"][0] + 1
    print(f"{sum(contexts.values())} records from {covered} steps -> {out}")
    for context, count in contexts.most_common():
        print(f"  {context:<10} {count}")


if __name__ == "__main__":
    main()
