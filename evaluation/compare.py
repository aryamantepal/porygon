"""Whether a named set of configs, and the runs made from them, is one comparison.

    uv run python -m evaluation.compare experiments/comparisons/firered_opus_chain2.json
    uv run python -m evaluation.compare experiments/comparisons/firered_opus_chain2.json runs/chain2-* --markdown

Configs are one comparison when they share environment, model, goal, budgets, trial count, and (when
present) the milestone list, and each `agent` block names a different player. Runs are one comparison
when each of those configs was run once, on the same commit, from a clean tree, on the same adapter
version, with the same SHA-256 for the ROM and the start state, and with the trial count the config
asks for. The ladder table is printed only then. Scoring is `evaluation.ladder`: progress comes from
the logs, which the runner filled from `get_progress()`. What a comparison claims, and the chain2 set:
docs/comparison.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluation.ladder import AXES, Ladder, is_run, load_run, summarize, svg, table

# Fields that define the trial. `agent` is the comparison, so it is not here. `milestones` is here
# when a config has it (an open-ended scoreboard); a set that mixes scoreboards is not one comparison.
CONTROLLED = ("environment", "model", "goal", "budgets", "trials", "milestones")
PINNED_FILES = ("rom", "state")


@dataclass(frozen=True)
class Comparison:
    name: str
    ladder: Path
    configs: tuple[Path, ...]
    note: str

    @classmethod
    def load(cls, path: Path) -> Comparison:
        path = path.resolve()
        spec = json.loads(path.read_text())
        root = _repo_root(path)
        configs = tuple(_resolve(root, item, path) for item in spec["configs"])
        if not configs:
            raise ValueError(f"{path} names no configs")
        return cls(spec["comparison"], _resolve(root, spec["ladder"], path), configs, spec.get("note", ""))


def _repo_root(path: Path) -> Path | None:
    for parent in path.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return None


def _resolve(root: Path | None, value: str, comparison: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    if root is None:
        raise ValueError(f"{comparison} is outside a checkout, so {value!r} needs to be an absolute path")
    return root / path


def load_specs(comparison: Comparison) -> list[tuple[str, dict[str, Any]]]:
    """`(filename, spec)` in the comparison's order."""
    specs = []
    for path in comparison.configs:
        if not path.is_file():
            raise ValueError(f"{path} is not a config file")
        specs.append((path.name, json.loads(path.read_text())))
    return specs


def config_problems(named: Sequence[tuple[str, Mapping[str, Any]]]) -> list[str]:
    """Empty when `named` is one comparison. Each item names the file and the field that breaks it."""
    if len(named) < 2:
        return ["a comparison needs at least two configs"]
    problems = []
    seen: dict[str, list[str]] = {}
    for name, spec in named:
        agent = spec.get("agent")
        agent_name = agent.get("name") if isinstance(agent, dict) else None
        if not agent_name:
            problems.append(f"{name} has no agent name")
            continue
        seen.setdefault(agent_name, []).append(name)
    for agent_name, group in seen.items():
        if len(group) > 1:
            problems.append(f"agent {agent_name} is in more than one config: {', '.join(group)}")
    ref_name, ref = named[0]
    for name, spec in named[1:]:
        for diff in _controlled_diffs(spec, ref):
            problems.append(f"{name} vs {ref_name} {diff}")
    return problems


def run_problems(named: Sequence[tuple[str, Mapping[str, Any]]], runs: Sequence[Any]) -> list[str]:
    """Empty when `runs` are one run of each config in `named`, on one commit and one start state.

    `runs` are `evaluation.ladder.Run` values (they carry the recorded `config.json`)."""
    by_agent = {spec["agent"]["name"]: (source, spec) for source, spec in named}
    problems, matched, commits, adapters, hashes = [], {}, [], [], {}
    for run in runs:
        recorded = run.config
        label = run.path.name
        agent_config = recorded.get("agent_config") if isinstance(recorded.get("agent_config"), Mapping) else {}
        agent_name = agent_config.get("name") or recorded.get("agent")
        if agent_name not in by_agent:
            problems.append(f"{label} is agent {agent_name!r}, which this comparison does not name")
            continue
        if agent_name in matched:
            problems.append(f"two runs are {agent_name}: {matched[agent_name].path.name} and {label}")
            continue
        matched[agent_name] = run
        source, spec = by_agent[agent_name]
        if recorded.get("agent") != agent_name:
            problems.append(f"{label} agent is {recorded.get('agent')!r}; its agent_config names {agent_name!r}")
        if agent_config != spec["agent"]:
            problems.append(f"{label} agent_config does not match {source}")
        for diff in _value_diffs(recorded.get("environment"), spec.get("environment"), "environment"):
            problems.append(f"{label} {diff}; {source} is the config")
        for diff in _value_diffs(recorded.get("model"), spec.get("model"), "model"):
            problems.append(f"{label} {diff}; {source} is the config")
        for diff in _value_diffs(_played_goal(recorded.get("goal"), recorded.get("task_id")), _played_goal(spec.get("goal")), "goal"):
            problems.append(f"{label} {diff}; {source} is the config")
        problems += _budget_problems(label, spec.get("budgets") or {}, recorded.get("budgets") or {}, source)
        if recorded.get("trials") != spec.get("trials"):
            problems.append(f"{label} records {recorded.get('trials')!r} trials; {source} asks for {spec.get('trials')!r}")
        problems += _trial_dir_problems(label, run.path, spec.get("trials"))
        code = recorded.get("code") if isinstance(recorded.get("code"), Mapping) else {}
        if code.get("dirty") is not False:
            problems.append(f"{label} code.dirty is {code.get('dirty')!r}; a comparison run comes from a clean tree")
        if not code.get("commit"):
            problems.append(f"{label} records no commit")
        else:
            commits.append((label, code["commit"]))
        adapters.append((label, recorded.get("adapter")))
        problems += _hash_problems(label, spec, recorded.get("files") or {}, hashes)
    for agent_name, (source, _spec) in by_agent.items():
        if agent_name not in matched:
            problems.append(f"no run for {agent_name} ({source})")
    shas = {sha for _, sha in commits}
    if len(shas) > 1:
        problems.append("commits differ: " + ", ".join(f"{label} {sha}" for label, sha in commits))
    if len({json.dumps(adapter, sort_keys=True) for _, adapter in adapters}) > 1:
        problems.append("adapter versions differ: " + ", ".join(f"{label} {adapter!r}" for label, adapter in adapters))
    for path, found in hashes.items():
        if len(found) > 1:
            problems.append(f"{path} hashes differ: " + ", ".join(f"{digest} ({', '.join(labels)})" for digest, labels in found.items()))
    return problems


def render(comparison: Comparison, named: Sequence[tuple[str, Mapping[str, Any]]], runs: Sequence[Any], *, markdown: bool) -> tuple[str, bool]:
    """The report, and whether it is a comparison. A false result has no ladder table."""
    problems = config_problems(named)
    if not problems and runs:
        problems = run_problems(named, runs)
    if problems:
        lines = [f"{comparison.name}: not one comparison.", *(f"- {problem}" for problem in problems)]
        return "\n".join(lines), False
    note = f"{comparison.note}\n\n" if comparison.note else ""
    if not runs:
        agents = ", ".join(spec["agent"]["name"] for _, spec in named)
        budgets = named[0][1].get("budgets") or {}
        body = (
            f"{comparison.name}: {len(named)} configs share the environment, model, goal, budgets, and trial count.\n"
            f"Agents: {agents}.\n"
            f"Press budget {budgets.get('max_steps')}, model-call budget {budgets.get('max_model_calls')}, "
            f"trials {named[0][1].get('trials')}.\n"
            "No run directories were passed, so there is no score."
        )
        return note + body, True
    ladder = Ladder.load(comparison.ladder)
    by_agent = {((run.config.get("agent_config") or {}).get("name") or run.config.get("agent")): run for run in runs}
    ordered = [by_agent[spec["agent"]["name"]] for _, spec in named]
    rows = [summarize(run, ladder) for run in ordered]
    commit = ordered[0].config["code"]["commit"]
    adapter = ordered[0].config.get("adapter")
    adapter_text = f"adapter {adapter['name']} {adapter['version']}" if isinstance(adapter, Mapping) else "no adapter version recorded"
    header = (
        f"{comparison.name}: {len(ordered)} runs, commit {commit}, {adapter_text}, trials {ordered[0].config.get('trials')}.\n\n"
        "Ladder score is the fraction of milestones reached. It is not task success; task success is each trial's outcome."
    )
    return note + header + "\n\n" + table(rows, ladder, markdown=markdown), True


def rows_for_svg(comparison: Comparison, named: Sequence[tuple[str, Mapping[str, Any]]], runs: Sequence[Any]):
    """The ladder rows in config order. Call only when `render` accepted the runs."""
    ladder = Ladder.load(comparison.ladder)
    by_agent = {((run.config.get("agent_config") or {}).get("name") or run.config.get("agent")): run for run in runs}
    return ladder, [summarize(by_agent[spec["agent"]["name"]], ladder) for _, spec in named]


# Diffs


def _controlled_diffs(spec: Mapping[str, Any], ref: Mapping[str, Any]) -> list[str]:
    found = []
    for key in CONTROLLED:
        found += _value_diffs(spec.get(key), ref.get(key), key)
    return found


def _value_diffs(left: Any, right: Any, prefix: str) -> list[str]:
    if left == right:
        return []
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        keys = list(dict.fromkeys([*left, *right]))
        found = []
        for key in keys:
            found += _value_diffs(left.get(key), right.get(key), f"{prefix}.{key}")
        return found
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        found = []
        for index, (item, other) in enumerate(zip(left, right)):
            found += _value_diffs(item, other, f"{prefix}[{index}]")
        return found
    return [f"{prefix}: {left!r} vs {right!r}"]


def _played_goal(goal: Any, task_id: Any = None) -> Any:
    """The goal as the runner plays it. A chain's task id is stored beside `goal` in `config.json`
    (`Chain.to_dict` leaves it out), and a missing note is the empty note the runner writes."""
    if not isinstance(goal, Mapping):
        return goal
    if "chain" in goal:
        levels = [
            {
                "task_id": level.get("task_id"),
                "text": level.get("text"),
                "success": level.get("success"),
                "max_steps": level.get("max_steps"),
                "note": level.get("note", ""),
            }
            for level in goal["chain"]
        ]
        return {"task_id": goal.get("task_id", task_id), "chain": levels}
    return {"task_id": goal.get("task_id", task_id), "text": goal.get("text"), "success": goal.get("success")}


def _budget_problems(label: str, source: Mapping[str, Any], recorded: Mapping[str, Any], config_name: str) -> list[str]:
    problems = []
    for key, value in source.items():
        if recorded.get(key) != value:
            problems.append(f"{label} budgets.{key} is {recorded.get(key)!r}; {config_name} says {value!r}")
    for key, value in recorded.items():
        if key not in source and value is not None:
            problems.append(f"{label} budgets.{key} is {value!r}; {config_name} leaves it unset")
    return problems


def _trial_dir_problems(label: str, run_dir: Path, expected: Any) -> list[str]:
    root = run_dir / "trials"
    if not root.is_dir():
        return [f"{label} has no trials directory"]
    present = [path for path in sorted(root.iterdir()) if path.is_dir() and (path / "steps.jsonl").is_file()]
    if len(present) != expected:
        return [f"{label} has {len(present)} trials with steps.jsonl; the config asks for {expected}"]
    return []


def _hash_problems(label: str, spec: Mapping[str, Any], files: Mapping[str, Any], hashes: dict[str, dict[str, list[str]]]) -> list[str]:
    environment = spec.get("environment") or {}
    problems = []
    for key in PINNED_FILES:
        path = environment.get(key)
        if not path:
            continue
        digest = files.get(path)
        if not isinstance(digest, str) or not digest:
            problems.append(f"{label} has no SHA-256 for {path}")
            continue
        hashes.setdefault(path, {}).setdefault(digest, []).append(label)
    return problems


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m evaluation.compare", description=__doc__.split("\n\n")[0])
    parser.add_argument("comparison", type=Path, help="a comparison file, e.g. experiments/comparisons/firered_opus_chain2.json")
    parser.add_argument("runs", nargs="*", type=Path, help="run directories; omit to check the configs and print no score")
    parser.add_argument("--markdown", action="store_true", help="a Markdown ladder table")
    parser.add_argument("--svg", type=Path, help="write the ladder curves here when the runs are one comparison")
    parser.add_argument("--x", choices=AXES, default="presses", help="the SVG's x axis (default presses)")
    args = parser.parse_args(argv)
    comparison = Comparison.load(args.comparison)
    named = load_specs(comparison)
    runs = []
    for path in args.runs:
        if not is_run(path):
            print(f"{comparison.name}: not one comparison.\n- {path} is not a run directory (no config.json and trials/)")
            raise SystemExit(1)
        try:
            runs.append(load_run(path))
        except (OSError, ValueError, json.JSONDecodeError) as error:
            print(f"{comparison.name}: not one comparison.\n- {path}: {error}")
            raise SystemExit(1) from error
    text, ok = render(comparison, named, runs, markdown=args.markdown)
    print(text)
    if ok and runs and args.svg:
        ladder, rows = rows_for_svg(comparison, named, runs)
        args.svg.write_text(svg(rows, ladder, args.x))
        print(f"wrote {args.svg}", file=sys.stderr)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
