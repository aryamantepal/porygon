"""Milestone ladders: how far each trial got, scored after the fact from the progress the runner logged.

    uv run python -m evaluation.ladder runs/a6-* --ladder experiments/ladders/firered.json
    uv run python -m evaluation.ladder runs/a6-* --ladder experiments/ladders/firered.json --markdown

A ladder is an ordered list of milestones. Each is a `Goal` whose success condition is matched against
`get_progress()` exactly as a goal is (`Goal.is_met`). A trial reaches a milestone at the first logged progress
that satisfies it, in any order, and keeps it: losing the condition later does not un-reach it. The score is the
fraction of the ladder reached, and `auc` is the area under milestones-reached against presses over the trial's
press budget; both run from 0 to 1. Only `config.json` and each trial's `steps.jsonl` are read, so this needs no
ROM and no model, works on a trial that has no `outcome.json`, and knows nothing about the game: ladders are data
(`experiments/ladders/`). What is scored and what it does not claim: docs/ladder.md.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from evaluation.goals import Goal

AXES = ("presses", "calls", "tokens")


@dataclass(frozen=True)
class Spent:
    """What a trial had used at some point: presses (environment steps), model calls, and tokens (prompt + completion)."""

    presses: int = 0
    calls: int = 0
    tokens: int = 0


@dataclass(frozen=True)
class Score:
    fraction: float  # milestones reached / milestones in the ladder
    auc: float  # area under milestones-reached vs presses over the press budget, normalized to [0, 1]


@dataclass(frozen=True)
class Trial:
    """One trial's `steps.jsonl` records (whole, or as `read_records` keeps them) and its press budget (`budgets.max_steps`)."""

    records: Sequence[Mapping[str, Any]]
    max_steps: int
    name: str = ""
    complete: bool = True  # False when there is no outcome.json: the trial stopped partway


@dataclass(frozen=True)
class Ladder:
    """Ordered milestones. Each is a `Goal`; its `task_id` is the milestone id."""

    name: str
    milestones: tuple[Goal, ...]

    def __post_init__(self) -> None:
        if not self.milestones:
            raise ValueError(f"ladder {self.name!r} has no milestones")
        ids = [m.task_id for m in self.milestones]
        if len(set(ids)) < len(ids):
            raise ValueError(f"ladder {self.name!r} repeats a milestone id: {ids}")

    @classmethod
    def from_dict(cls, spec: Mapping[str, Any]) -> Ladder:
        """`{"ladder": name, "milestones": [{"id", "success", "text"?, "note"?}, ...]}`."""
        return cls(spec["ladder"], tuple(Goal(m["id"], m.get("text", ""), m["success"]) for m in spec["milestones"]))

    @classmethod
    def load(cls, path: Path) -> Ladder:
        return cls.from_dict(json.loads(Path(path).read_text()))

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(m.task_id for m in self.milestones)

    def reached(self, records: Iterable[Mapping[str, Any]]) -> dict[str, Spent | None]:
        """Per milestone, in ladder order: what the trial had spent at the first record whose progress satisfies it
        (0 presses if it held at reset), or None if no logged progress ever did."""
        return _scan(self.milestones, records)[0]

    def score(self, trial: Trial) -> Score:
        return _score(self.reached(trial.records), trial.max_steps)


def _walk(records: Iterable[Mapping[str, Any]]) -> Iterator[tuple[Spent, Mapping[str, Any] | None, int]]:
    """(spent so far, progress, failed calls so far) after each record. A record without `progress` (an invalid
    decision, a trial_end) carries the last one; its model calls still count. A record's `step` is the presses made by then."""
    presses = calls = tokens = failed = 0
    progress: Mapping[str, Any] | None = None
    for record in records:
        made = (record.get("decision") or {}).get("calls") or () if record.get("kind") == "decision" else ()
        if record.get("kind") == "trial_end":  # the review (a reflection, say) is spent after the last press
            made = (record.get("review") or {}).get("calls") or ()
        calls += len(made)
        tokens += sum((call.get("prompt_tokens") or 0) + (call.get("completion_tokens") or 0) for call in made)
        failed += sum(1 for call in made if call.get("error"))
        if isinstance(record.get("step"), int):
            presses = record["step"]
        if isinstance(record.get("progress"), Mapping):
            progress = record["progress"]
        yield Spent(presses, calls, tokens), progress, failed


def _scan(milestones: Sequence[Goal], records: Iterable[Mapping[str, Any]]) -> tuple[dict[str, Spent | None], Spent, set[str], int]:
    """First reach per milestone, the trial's total spending, every progress key the log reported, and failed calls."""
    first: dict[str, Spent | None] = {m.task_id: None for m in milestones}
    spent, keys, failed = Spent(), set(), 0
    for spent, progress, failed in _walk(records):
        if progress is None:
            continue
        keys.update(progress)
        for milestone in milestones:
            if first[milestone.task_id] is None and milestone.is_met(progress):
                first[milestone.task_id] = spent
    return first, spent, keys, failed


def _score(reached: Mapping[str, Spent | None], max_steps: int) -> Score:
    hits = [spent for spent in reached.values() if spent is not None]
    fraction = len(hits) / len(reached)
    if max_steps <= 0:  # no press was allowed, so the curve is its value at reset
        return Score(fraction, fraction)
    # A milestone first reached after p presses is on the curve for the last max_steps - p of max_steps presses.
    return Score(fraction, sum(max(0, max_steps - spent.presses) for spent in hits) / (max_steps * len(reached)))


# Reading run directories


@dataclass(frozen=True)
class Run:
    path: Path
    config: Mapping[str, Any]
    trials: tuple[Trial, ...]


def is_run(path: Path) -> bool:
    return (path / "config.json").is_file() and (path / "trials").is_dir()


def _slim(record: Mapping[str, Any]) -> dict[str, Any]:
    """The fields scoring reads. The observation and the trace, most of a FireRed record's size, are dropped."""
    slim = {key: record[key] for key in ("kind", "step", "progress", "invalid") if key in record}
    for key in ("decision", "review"):
        calls = (record.get(key) or {}).get("calls")
        if calls:
            slim[key] = {"calls": [{field: call.get(field) for field in ("prompt_tokens", "completion_tokens", "error")} for call in calls]}
    return slim


def read_records(path: Path, *, complete: bool = True) -> list[dict[str, Any]]:
    """A `steps.jsonl`, each record cut to the fields scoring reads. A trial that stopped partway may end in a
    half-written line, which is dropped; any other line that is not a JSON object is an error, because scoring
    around it would hide a damaged log."""
    records, bad, later = [], None, False
    with path.open() as log:
        for number, line in enumerate(log, 1):
            if not line.strip():
                continue
            if bad is not None:
                later = True
                break
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                record = None
            if isinstance(record, dict):
                records.append(_slim(record))
            else:
                bad = number
    if bad is not None and (complete or later):
        raise ValueError(f"{path}:{bad} is not a JSON record")
    return records


def load_run(run_dir: Path) -> Run:
    """A run directory as the runner writes it. Trials need only `steps.jsonl`; one with no records is left out."""
    config = json.loads((run_dir / "config.json").read_text())
    try:
        max_steps = int(config["budgets"]["max_steps"])
    except (KeyError, TypeError):
        raise ValueError(f"{run_dir / 'config.json'} has no budgets.max_steps") from None
    trials = []
    for trial_dir in sorted(path for path in (run_dir / "trials").iterdir() if path.is_dir()):
        if not (trial_dir / "steps.jsonl").is_file():
            continue
        complete = (trial_dir / "outcome.json").is_file()
        records = read_records(trial_dir / "steps.jsonl", complete=complete)
        if records:
            trials.append(Trial(tuple(records), max_steps, trial_dir.name, complete))
    return Run(run_dir, config, tuple(trials))


def summarize(run: Run, ladder: Ladder) -> dict[str, Any]:
    """One run against one ladder: every trial's first reaches and score, and per-milestone medians."""
    budgets = run.config.get("budgets") or {}
    trials, seen = [], set()
    for trial in run.trials:
        reached, spent, keys, failed = _scan(ladder.milestones, trial.records)
        seen |= keys
        score = _score(reached, trial.max_steps)
        trials.append(
            {
                "trial": trial.name,
                "complete": trial.complete,
                "spent": asdict(spent),
                "failed_calls": failed,  # calls that returned an error, e.g. the model server was down
                "reached": {key: asdict(value) if value else None for key, value in reached.items()},
                "fraction": score.fraction,
                "auc": score.auc,
            }
        )

    def median(values: list[int]) -> float | None:
        return statistics.median(values) if values else None

    first_reach = {}
    for milestone in ladder.milestones:
        hits = [t["reached"][milestone.task_id] for t in trials if t["reached"][milestone.task_id]]
        first_reach[milestone.task_id] = {
            "trials": len(hits),
            # False when no trial's progress ever had every key the milestone names (a run from before the
            # adapter reported it), so "not reached" means "not observable" there.
            "observable": set(milestone.success) <= seen,
            **{axis: median([hit[axis] for hit in hits]) for axis in AXES},
        }
    return {
        "run": run.path.name,
        "path": str(run.path),
        "task": run.config.get("task_id"),
        "agent": run.config.get("agent"),
        "model": (run.config.get("model") or {}).get("id"),
        "ladder": ladder.name,
        "milestones": list(ladder.ids),
        "budget": {"presses": budgets.get("max_steps"), "calls": budgets.get("max_model_calls"), "tokens": budgets.get("max_tokens")},
        "trials": trials,
        "score": statistics.mean(t["fraction"] for t in trials) if trials else None,
        "auc": statistics.mean(t["auc"] for t in trials) if trials else None,
        "first_reach": first_reach,
    }


# Tables


def _number(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:,.1f}" if isinstance(value, float) and not value.is_integer() else f"{int(value):,}"


def _unanswered(trial: Mapping[str, Any]) -> bool:
    """The trial made model calls and every one failed, so it measured the server, not the player."""
    return trial["spent"]["calls"] > 0 and trial["failed_calls"] == trial["spent"]["calls"]


def table(rows: Sequence[Mapping[str, Any]], ladder: Ladder, *, markdown: bool = False) -> str:
    headers = ["run", "trials", "press budget", f"reached (of {len(ladder.ids)})", *ladder.ids, "score", "auc"]
    body = []
    for row in rows:
        n = len(row["trials"])
        reached = " ".join(
            f"{sum(v is not None for v in t['reached'].values())}{'' if t['complete'] else '*'}{'!' if _unanswered(t) else ''}" for t in row["trials"]
        )
        cells = [row["run"], str(n), _number(row["budget"]["presses"]), reached or "-"]
        for key in ladder.ids:
            first = row["first_reach"][key]
            cells.append(f"{_number(first['presses'])} ({first['trials']}/{n})" if first["observable"] else "n/a")
        cells += ["-" if row[key] is None else f"{row[key]:.2f}" for key in ("score", "auc")]
        body.append(cells)
    notes = [
        f"Ladder {ladder.name}. reached: milestones reached in each trial. A milestone column: median presses at first reach, "
        "over the trials that reached it (reached/trials); n/a: no trial ever logged its progress key. score: mean fraction "
        "of the ladder reached. auc: mean area under the fraction reached vs presses, over the press budget (0 to 1)."
    ]
    if any(not t["complete"] for row in rows for t in row["trials"]):
        notes.append("Trials marked * have no outcome.json: they stopped partway and are scored from steps.jsonl.")
    if any(_unanswered(t) for row in rows for t in row["trials"]):
        notes.append("Trials marked ! made model calls and every one failed (the model server was down, say); they still count in score and auc.")
    if markdown:
        lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers), *("| " + " | ".join(cells) + " |" for cells in body)]
        return "\n\n".join([notes[0], "\n".join(lines), *notes[1:]])
    widths = [max(len(cells[i]) for cells in [headers, *body]) for i in range(len(headers))]
    lines = ["  ".join(cell.ljust(width) for cell, width in zip(cells, widths)).rstrip() for cells in [headers, *body]]
    return "\n".join([*lines, "", *notes])


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m evaluation.ladder", description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", type=Path, help="run directories, e.g. runs/a6-*; other paths are skipped")
    parser.add_argument("--ladder", type=Path, required=True, help="a ladder file, e.g. experiments/ladders/firered.json")
    form = parser.add_mutually_exclusive_group()
    form.add_argument("--json", action="store_true", help="every run with each trial's first reaches and score")
    form.add_argument("--markdown", action="store_true", help="a Markdown table instead of aligned text")
    args = parser.parse_args(argv)
    ladder = Ladder.load(args.ladder)
    paths = sorted(set(args.runs), key=lambda path: path.name)
    runs = [path for path in paths if is_run(path)]
    if not runs:
        parser.error("none of the paths is a run directory (one that holds config.json and trials/)")
    if len(runs) < len(paths):
        print(f"skipped {len(paths) - len(runs)} paths that are not run directories", file=sys.stderr)
    rows = [summarize(load_run(path), ladder) for path in runs]
    print(json.dumps(rows, indent=2) if args.json else table(rows, ladder, markdown=args.markdown))


if __name__ == "__main__":
    main()
