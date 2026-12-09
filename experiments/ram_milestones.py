"""Save-state split comparison across harnesses.

    python -m experiments.ram_milestones --rom roms/firered.gba \
        --splits starter=saves/starter.state gym_leader=saves/gym_leader.state \
        --harness react --harness direct --model qwen3.8:27b-mlx --steps 200 \
        --out runs/ram_milestones

Each `--splits` entry is `name=path/to/save.state`. For every (harness,
split) the runner loads the state, lets the player act for up to `--steps`
presses, extracts the deterministic RAM state after every step
(`FireRedEnv.ram_state`), and grades the ordered milestone chain
(evaluation/ram_milestones.py) plus repeated-tile stall detection. The comparison
across harnesses is written to `<out>/comparison.json` and
`<out>/comparison.md`. Runs and states stay out of git; only the code does.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from agents.protocol import Player, TrialOutcome
from environments.protocol import Environment, ObservationMode
from environments.pokemon_firered.milestones import FIRERED_MILESTONES as _FIRERED_CHAIN
from evaluation.ram_milestones import Milestone, OrderedMilestoneGrader, StallDetector

FIRERED_MILESTONES = tuple(Milestone(name, check) for name, check in _FIRERED_CHAIN)
GOAL_TEXT = "Progress as far as you can; milestones are graded from the game state, in order."


@dataclass
class SplitResult:
    harness: str
    split: str
    steps: int = 0
    decisions: int = 0
    invalid_decisions: int = 0
    frames: int = 0
    milestones: list[str] = field(default_factory=list)
    met: dict[str, bool] = field(default_factory=dict)
    reached: int = 0
    first_unmet: str | None = None
    stalled: bool = False
    stall_step: int | None = None
    final_state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_split(
    env: Environment,
    player: Player,
    *,
    harness: str,
    split: str,
    max_steps: int,
    milestones: Sequence[Milestone] = FIRERED_MILESTONES,
    stall_window: int = 20,
    stall_min_distinct: int = 3,
) -> SplitResult:
    """Run one player from one save state, grading milestones and stalls from the RAM state each step."""
    grader = OrderedMilestoneGrader(milestones)
    stall = StallDetector(stall_window, stall_min_distinct)
    result = SplitResult(harness=harness, split=split, milestones=[m.name for m in milestones])

    def observe_ram() -> dict[str, Any]:
        state = env.ram_state()  # type: ignore[attr-defined]
        grader.observe(state)
        stall.observe(state["map"][0], state["map"][1], state["x"], state["y"])
        return state

    env.reset()
    player.start_trial(GOAL_TEXT)
    result.final_state = observe_ram()
    while result.steps < max_steps and result.decisions < 2 * max_steps:
        decision = player.decide(env.observe(), env.legal_actions())
        result.decisions += 1
        if decision.action is None:
            result.invalid_decisions += 1
            continue
        step = env.step(decision.action)
        result.steps += 1
        result.frames += step.frames_advanced
        result.final_state = observe_ram()
    report = grader.report()
    result.met = report.met
    result.reached = report.reached
    result.first_unmet = report.first_unmet
    result.stalled = stall.stalled
    result.stall_step = stall.stall_step
    player.end_trial(TrialOutcome(result.reached == len(milestones), "max_steps", result.steps))
    return result


def comparison_rows(results: Sequence[SplitResult]) -> list[dict[str, Any]]:
    return [r.to_dict() for r in results]


def render_markdown(rows: Sequence[Mapping[str, Any]], milestones: Sequence[str]) -> str:
    """One row per (harness, split): a ✓ per milestone met in order, then reached, stall, steps, frames."""
    header = ["harness", "split", *milestones, "reached", "stalled", "steps", "frames"]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    for row in rows:
        cells = [row["harness"], row["split"]]
        for name in milestones:
            cells.append("✓" if row["met"].get(name) else "·")
        cells += [f'{row["reached"]}/{len(milestones)}', "yes" if row["stalled"] else "no", str(row["steps"]), str(row["frames"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_comparison(out_dir: Path, rows: Sequence[Mapping[str, Any]], milestones: Sequence[str]) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "comparison.json"
    md_path = out_dir / "comparison.md"
    json_path.write_text(json.dumps({"milestones": list(milestones), "rows": list(rows)}, indent=2) + "\n")
    md_path.write_text(render_markdown(rows, milestones))
    return json_path, md_path


def _parse_splits(entries: Sequence[str]) -> list[tuple[str, Path]]:
    splits = []
    for entry in entries:
        name, sep, path = entry.partition("=")
        if not sep or not name or not path:
            raise ValueError(f"--splits entries are name=path, got {entry!r}")
        splits.append((name, Path(path)))
    return splits


def main(
    argv: Sequence[str] | None = None,
    *,
    make_emulator: Callable[[Path], Any] | None = None,
    make_player: Callable[[str, Any], Player] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", required=True, metavar="NAME=SAVE_STATE")
    parser.add_argument("--harness", dest="harnesses", action="append", required=True, help="agent name, repeatable")
    parser.add_argument("--model", required=True, help="model id for every harness")
    parser.add_argument("--agent-config", type=Path, help="experiment config whose 'agent' block the harnesses reuse")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--stall-window", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if make_emulator is None:
        from environments.pokemon_firered.emulator import MgbaEmulator

        make_emulator = MgbaEmulator
    if make_player is None:
        from experiments.run import make_model, make_player as _make_player

        model = make_model({"id": args.model})
        agent_spec = json.loads(args.agent_config.read_text())["agent"] if args.agent_config else {}
        make_player = lambda name: _make_player({**agent_spec, "name": name}, model)  # noqa: E731

    milestones = [m.name for m in FIRERED_MILESTONES]
    rows = []
    for harness in args.harnesses:
        player = make_player(harness)
        for split_name, split_path in _parse_splits(args.splits):
            from environments.pokemon_firered import FireRedConfig, FireRedEnv

            env = FireRedEnv(FireRedConfig(rom_path=args.rom, initial_state=split_path, mode=ObservationMode.STRUCTURED), make_emulator=make_emulator)
            result = run_split(
                env,
                player,
                harness=harness,
                split=split_name,
                max_steps=args.steps,
                stall_window=args.stall_window,
            )
            rows.append(result.to_dict())
            print(f"{harness} @ {split_name}: reached {result.reached}/{len(milestones)}, stalled={result.stalled}, steps={result.steps}")
    json_path, md_path = write_comparison(args.out, rows, milestones)
    print(f"wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
