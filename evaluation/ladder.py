"""Milestone ladders: how far each trial got, scored after the fact from the progress the runner logged.

    uv run python -m evaluation.ladder runs/a6-* --ladder experiments/ladders/firered.json
    uv run python -m evaluation.ladder runs/a6-* --ladder experiments/ladders/firered.json --markdown --svg calls.svg --x calls

A ladder is an ordered list of milestones. Each is a `Goal` whose success condition is matched against
`get_progress()` exactly as a goal is (`Goal.is_met`). A trial reaches a milestone at the first logged progress
that satisfies it, in any order, and keeps it: losing the condition later does not un-reach it. The score is the
fraction of the ladder reached, and `auc` is the area under milestones-reached against presses over the trial's
press budget; both run from 0 to 1. A milestone whose progress keys the trial never logged (a log from before the
adapter reported them) is n/a for that trial: it is left out of the trial's denominator, not counted as failed. Only `config.json` and each trial's `steps.jsonl` are read, so this needs no
ROM and no model, works on a trial that has no `outcome.json`, and knows nothing about the game: ladders are data
(`experiments/ladders/`). What is scored and what it does not claim: docs/ladder.md.
"""

from __future__ import annotations

import argparse
import html
import json
import math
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
    fraction: float  # milestones reached / milestones observable in this trial's log
    auc: float  # area under milestones-reached vs presses over the press budget, normalized to [0, 1]
    of: int  # the denominator: milestones whose progress keys the trial logged (the ladder's, less any n/a)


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

    def to_list(self) -> list[dict[str, Any]]:
        """The milestones as data, the `milestones` list `from_dict` reads."""
        return [{"id": m.task_id, "text": m.text, "success": dict(m.success)} for m in self.milestones]

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(m.task_id for m in self.milestones)

    def reached(self, records: Iterable[Mapping[str, Any]]) -> dict[str, Spent | None]:
        """Per milestone, in ladder order: what the trial had spent at the first record whose progress satisfies it
        (0 presses if it held at reset), or None if no logged progress ever did."""
        return _scan(self.milestones, records)[0]

    def score(self, trial: Trial) -> Score:
        reached, _, keys, _ = _scan(self.milestones, trial.records)
        return _score(reached, trial.max_steps, self.observable(keys))

    def observable(self, keys: Iterable[str]) -> tuple[str, ...]:
        """The milestones whose every top-level progress key is in `keys`; the rest are n/a for a log that never had them."""
        keys = set(keys)
        return tuple(m.task_id for m in self.milestones if set(m.success) <= keys)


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


def _score(reached: Mapping[str, Spent | None], max_steps: int, observable: Iterable[str]) -> Score:
    """Score over the `observable` milestones only. A milestone that is n/a for the trial is in neither the
    numerator nor the denominator, so a log from before the adapter reported a key scores out of the rungs it could see."""
    ids = tuple(observable)
    hits = [reached[i] for i in ids if reached[i] is not None]
    if not ids:
        return Score(0.0, 0.0, 0)
    fraction = len(hits) / len(ids)
    if max_steps <= 0:  # no press was allowed, so the curve is its value at reset
        return Score(fraction, fraction, len(ids))
    # A milestone first reached after p presses is on the curve for the last max_steps - p of max_steps presses.
    return Score(fraction, sum(max(0, max_steps - spent.presses) for spent in hits) / (max_steps * len(ids)), len(ids))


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
        score = _score(reached, trial.max_steps, ladder.observable(keys))
        trials.append(
            {
                "trial": trial.name,
                "complete": trial.complete,
                "spent": asdict(spent),
                "failed_calls": failed,  # calls that returned an error, e.g. the model server was down
                "reached": {key: asdict(value) if value else None for key, value in reached.items()},
                "fraction": score.fraction,
                "of": score.of,  # milestones in the denominator: the ladder's, less any n/a for this trial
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


def _score_cell(row: Mapping[str, Any], total: int) -> str:
    """The score, with its denominator when some trial left a milestone out as n/a: `0.40 (of 5)`, or `(of 5-6)` when trials differ."""
    sizes = sorted({t["of"] for t in row["trials"]})
    if sizes == [total]:
        return f"{row['score']:.2f}"
    return f"{row['score']:.2f} (of {sizes[0] if len(sizes) == 1 else f'{sizes[0]}-{sizes[-1]}'})"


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
        cells += ["-" if row["score"] is None else _score_cell(row, len(ladder.ids)), "-" if row["auc"] is None else f"{row['auc']:.2f}"]
        body.append(cells)
    notes = [
        f"Ladder {ladder.name}. reached: milestones reached in each trial. A milestone column: median presses at first reach, "
        "over the trials that reached it (reached/trials); n/a: no trial ever logged its progress key. score: mean fraction "
        "of the ladder reached, out of the milestones a trial's log could show; a milestone n/a for a trial is left out of its "
        "denominator, and the table then gives it, e.g. 0.40 (of 5). auc: mean area under the fraction reached vs presses, over the press budget (0 to 1)."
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


# SVG: stdlib only

# Categorical colors in a fixed, colorblind-checked order (light, then dark surface). They are never cycled:
# past eight runs the chart splits into panels of eight that share both axes.
_LIGHT = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
_DARK = ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263")
_CHROME = {  # name: (light, dark)
    "surface": ("#ffffff", "#191919"), "ink": ("#191919", "#efefef"), "ink-2": ("#666666", "#9c9c9c"),
    "grid": ("#e7e7e7", "#303030"), "axis": ("#c2c2c2", "#474747"),
}
_X_TITLES = {"presses": "presses (environment steps)", "calls": "model calls", "tokens": "tokens (prompt + completion)"}
_W, _LEFT, _RIGHT, _TOP, _PLOT_H, _ROW = 760, 64, 24, 64, 240, 18


def _style() -> str:
    def block(mode: int) -> str:
        names = {**{name: pair[mode] for name, pair in _CHROME.items()}, **{f"s{i}": pair[mode] for i, pair in enumerate(zip(_LIGHT, _DARK))}}
        return "svg { " + " ".join(f"--{name}: {color};" for name, color in names.items()) + " }"

    # Each rule names the light color first, so a renderer without CSS variables still draws the light chart.
    rules = [
        block(0), "@media (prefers-color-scheme: dark) { " + block(1) + " }",
        ".bg { fill: #ffffff; fill: var(--surface); }",
        "text { fill: #666666; fill: var(--ink-2); font-size: 12px; font-variant-numeric: tabular-nums; }",
        ".title { fill: #191919; fill: var(--ink); font-size: 14px; font-weight: 600; }",
        ".grid { stroke: #e7e7e7; stroke: var(--grid); stroke-width: 1; }",
        ".axis { stroke: #c2c2c2; stroke: var(--axis); stroke-width: 1; }",
        ".line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }",
        ".band { stroke: none; fill-opacity: 0.12; }",
        ".dot { stroke: #ffffff; stroke: var(--surface); stroke-width: 2; }",
    ]
    for i, color in enumerate(_LIGHT):
        rules += [f".s{i} {{ stroke: {color}; stroke: var(--s{i}); }}", f".f{i} {{ fill: {color}; fill: var(--s{i}); }}"]
    return "\n".join(rules)


def _ticks(top: float, count: int = 5) -> list[float]:
    if top <= 0:
        return [0]
    raw = top / count
    magnitude = 10 ** math.floor(math.log10(raw))
    step = max(1, next(m * magnitude for m in (1, 2, 5, 10) if m * magnitude >= raw))  # presses, calls, tokens are counts
    return [i * step for i in range(int(top / step + 1e-9) + 1)]


def _tick_label(value: float) -> str:
    for size, suffix in ((1e6, "M"), (1e4, "K")):
        if abs(value) >= size:
            return f"{value / (1e3 if suffix == 'K' else size):g}{suffix}"
    return f"{value:,g}"


def curve(row: Mapping[str, Any], total: int, axis: str) -> tuple[float, list[tuple[float, float, float, float]]]:
    """A `summarize` row as a curve: its x extent (the run's budget on `axis`, or the most any trial spent if that is
    more or there is no budget) and, at 0 and at every first reach, (x, mean, min, max) of the fraction of the
    ladder reached across trials. Each value holds until the next x."""
    trials = row["trials"]
    extent = max([row["budget"][axis] or 0, *(t["spent"][axis] for t in trials)])
    xs = sorted({0, extent, *(hit[axis] for t in trials for hit in t["reached"].values() if hit)})
    points = []
    for x in xs:
        values = [sum(1 for hit in t["reached"].values() if hit and hit[axis] <= x) / total for t in trials]
        points.append((x, statistics.mean(values), min(values), max(values)))
    return extent, points


def svg(rows: Sequence[Mapping[str, Any]], ladder: Ladder, axis: str = "presses") -> str:
    """Mean fraction of the ladder reached vs `axis` (line), min to max across trials (band), one line per run."""
    total = len(ladder.ids)
    curves = [(row, *curve(row, total, axis)) for row in rows if row["trials"]]
    x_top = max([1, *(extent for _, extent, _ in curves)])
    plot_w = _W - _LEFT - _RIGHT
    panels = [curves[i : i + len(_LIGHT)] for i in range(0, len(curves), len(_LIGHT))] or [[]]
    y_ticks = list(range(total + 1)) if total <= 10 else [t for t in _ticks(total) if t <= total]
    captions = [
        "Line: mean over trials. Band: lowest to highest trial.",
        "Dot: the run's budget, or the most any trial spent when that is more or there is no budget.",
    ]
    if curves and not any(extent for _, extent, _ in curves):
        captions.append(f"No run here used any {_X_TITLES[axis].split(' (')[0]}, so every line is a single point at 0.")
    parts, top = [], 0
    for number, panel in enumerate(panels, 1):
        plot_top = top + _TOP + 16 * (len(captions) - 1)  # room for every caption line
        legend_top = plot_top + _PLOT_H + 64

        def sx(x: float) -> float:
            return _LEFT + x / x_top * plot_w

        def sy(fraction: float) -> float:
            return plot_top + (1 - fraction) * _PLOT_H

        of = f" ({number} of {len(panels)})" if len(panels) > 1 else ""
        parts.append(f'<text class="title" x="{_LEFT}" y="{top + 24}">{html.escape(ladder.name)} ladder: fraction reached vs {axis}{of}</text>')
        parts += [f'<text x="{_LEFT}" y="{top + 44 + 16 * i}">{html.escape(caption)}</text>' for i, caption in enumerate(captions)]
        for tick in y_ticks:
            y = sy(tick / total)
            label = f"{tick / total:.2f}".rstrip("0").rstrip(".")
            parts += [f'<line class="grid" x1="{_LEFT}" x2="{_W - _RIGHT}" y1="{y:.1f}" y2="{y:.1f}"/>', f'<text x="{_LEFT - 8}" y="{y + 4:.1f}" text-anchor="end">{label}</text>']
        for tick in _ticks(x_top):
            parts.append(f'<text x="{sx(tick):.1f}" y="{plot_top + _PLOT_H + 18}" text-anchor="middle">{_tick_label(tick)}</text>')
        parts += [
            f'<line class="axis" x1="{_LEFT}" x2="{_W - _RIGHT}" y1="{plot_top + _PLOT_H}" y2="{plot_top + _PLOT_H}"/>',
            f'<text x="{_LEFT + plot_w / 2:.1f}" y="{plot_top + _PLOT_H + 38}" text-anchor="middle">{_X_TITLES[axis]}</text>',
            f'<text x="16" y="{plot_top + _PLOT_H / 2:.1f}" text-anchor="middle" transform="rotate(-90 16 {plot_top + _PLOT_H / 2:.1f})">fraction of the {total} milestones reached</text>',
        ]
        bands, lines, dots, legend = [], [], [], []  # drawn in that order, so no band covers another run's line
        for slot, (row, extent, points) in enumerate(panel):

            def steps(column: int) -> list[str]:
                coords = []
                for i, point in enumerate(points):
                    end = points[i + 1][0] if i + 1 < len(points) else extent
                    coords += [f"{sx(point[0]):.1f},{sy(point[column]):.1f}", f"{sx(end):.1f},{sy(point[column]):.1f}"]
                return coords

            last = points[-1]
            label = html.escape(
                f"{row['run']}: {len(row['trials'])} trials, {last[1] * total:.2f} of {total} milestones on average "
                f"({last[2] * total:g} to {last[3] * total:g}), score {row['score']:.2f}, auc {row['auc']:.2f}"
            )
            bands.append(f'<path class="band f{slot}" d="M{" L".join(steps(3) + steps(2)[::-1])} Z"><title>{label}</title></path>')
            lines.append(f'<path class="line s{slot}" d="M{" L".join(steps(1))}"><title>{label}</title></path>')
            dots.append(f'<circle class="dot f{slot}" cx="{sx(extent):.1f}" cy="{sy(last[1]):.1f}" r="4"><title>{label}</title></circle>')
            y = legend_top + slot * _ROW
            legend += [
                f'<line class="line s{slot}" x1="{_LEFT}" x2="{_LEFT + 20}" y1="{y}" y2="{y}"/>',
                f'<text x="{_LEFT + 28}" y="{y + 4}">{html.escape(row["run"])} ({len(row["trials"])} trials)</text>',
            ]
        parts += bands + lines + dots + legend
        top = legend_top + max(1, len(panel)) * _ROW + 8
    names = ", ".join(row["run"] for row, _, _ in curves) or "no trials"
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{_W}" height="{top}" viewBox="0 0 {_W} {top}" role="img" '
            "font-family=\"system-ui, -apple-system, 'Segoe UI', sans-serif\">",
            f"<title>{html.escape(ladder.name)} ladder: fraction reached vs {axis}</title>",
            f"<desc>{html.escape(names)}</desc>",
            f"<style>\n{_style()}\n</style>",
            f'<rect class="bg" width="{_W}" height="{top}"/>',
            *parts,
            "</svg>",
        ]
    ) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m evaluation.ladder", description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", type=Path, help="run directories, e.g. runs/a6-*; other paths are skipped")
    parser.add_argument("--ladder", type=Path, required=True, help="a ladder file, e.g. experiments/ladders/firered.json")
    form = parser.add_mutually_exclusive_group()
    form.add_argument("--json", action="store_true", help="every run with each trial's first reaches and score")
    form.add_argument("--markdown", action="store_true", help="a Markdown table instead of aligned text")
    parser.add_argument("--svg", type=Path, help="write the fraction of the ladder reached vs --x to this file, one line per run")
    parser.add_argument("--x", choices=AXES, default="presses", help="the SVG's x axis (default presses); the table and the score always use presses")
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
    if args.svg:
        args.svg.write_text(svg(rows, ladder, args.x))
        print(f"wrote {args.svg}", file=sys.stderr)


if __name__ == "__main__":
    main()
