"""Generate a deterministic synthetic GridWorld run via `evaluation.runner` and export it.

Used to build the sample replay bundle at `viewer-fixtures/gridworld/` without
requiring an external model server or ROM. The intermediate run directory uses
the exact format written by `evaluation/runner.py`.

    uv run --group replay python -m experiments.make_gridworld_fixture --out viewer-fixtures/gridworld
    rm -rf viewer/public/replays/gridworld && cp -R viewer-fixtures/gridworld viewer/public/replays/gridworld

The two copies must stay identical (tests/test_replay_bundle.py checks).
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from agents.models import ScriptedModel
from agents.react import ReAct
from environments.gridworld import GridWorld, GridWorldConfig
from environments.protocol import ObservationMode
from evaluation.goals import Goal
from evaluation.replay_export import export_replay
from evaluation.runner import Budgets, run

SCRIPTED_TURNS: list[tuple[str, str]] = [
    ("RIGHT", "I am in the house at [1, 1]. The person is at [3, 2] and the door to town is at [3, 4]. Moving right toward the person."),
    ("UP", "Checking the north tile first to map the top wall."),
    ("DOWN", "North is blocked by a wall, so my position stayed [2, 1]. Moving south to line up with the person at [3, 2]."),
    ("RIGHT", "The person stands directly to my right at [3, 2], but I am facing DOWN. Pressing RIGHT turns me to face them."),
    ("A", "Now facing the person at [3, 2]. Pressing A to talk and learn where the milestone is."),
    ("A", "The person says the milestone is in the southeast corner of town, past the tall grass. Closing the dialogue."),
    ("DOWN", "Heading south toward the door at [3, 4] to leave the house."),
    ("RIGHT", "Stepping east to align with the door column x = 3."),
    ("DOWN", "Walking through the door at [3, 4] to enter town."),
    ("DOWN", "Entered town at [4, 2]. The milestone is southeast at [7, 4] beyond the grass. Stepping south into the grass."),
    ("A", "A wild creature appeared in the tall grass (HP 3/3)! Using Tackle to weaken it before catching."),
    ("A", "Wild creature is at 2/3 HP. Using Tackle once more so it drops to 1 HP."),
    ("DOWN", "Wild creature is at 1/3 HP and catchable. Moving the battle cursor down toward the Ball option."),
    ("DOWN", "Moving the battle cursor down one more slot to select Ball."),
    ("A", "Cursor is on Ball with the creature at 1 HP. Throwing the Ball to catch it!"),
    ("RIGHT", "Caught the creature and exited battle at [4, 3]. Heading east toward the milestone at [7, 4]."),
    ("RIGHT", "Continuing east across the grass to [6, 3]."),
    ("RIGHT", "One more step east to align with column x = 7 above the milestone."),
    ("DOWN", "Stepping south onto the golden milestone tile at [7, 4]!"),
]


def generate_fixture(out_dir: Path, *, scale: int = 2) -> Path:
    turns = iter(SCRIPTED_TURNS)

    def reply(messages) -> str:
        action, thought = next(turns)
        return f"Thought: {thought}\nAction: {action}"

    env = GridWorld(GridWorldConfig(mode=ObservationMode.BOTH))
    player = ReAct(ScriptedModel(reply), history_turns=10)
    goal = Goal(
        task_id="gridworld-milestone",
        text="Talk to the person in the house, explore town, and reach the milestone.",
        success={"milestone": True},
    )

    with tempfile.TemporaryDirectory(prefix="porygon-gridworld-run-") as tmp:
        run_dir = Path(tmp) / "run"
        results = run(
            run_dir=run_dir,
            env=env,
            player=player,
            goal=goal,
            budgets=Budgets(max_steps=40),
            trials=1,
            config={
                "environment": {"name": "gridworld", "mode": "both"},
                "model": {"provider": "scripted", "id": "synthetic-gridworld-v1"},
                "agent_config": {"name": "react", "history_turns": 10},
            },
        )
        assert results[0].success, f"expected scripted fixture run to succeed, got {results[0]}"
        export_replay(run_dir, trial=0, out_dir=out_dir, scale=scale)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the synthetic GridWorld sample replay bundle.")
    parser.add_argument("--out", type=Path, default=Path("viewer-fixtures/gridworld"))
    parser.add_argument("--scale", type=int, default=2)
    args = parser.parse_args()
    generate_fixture(args.out, scale=args.scale)
    print(f"wrote fixture bundle to {args.out}")


if __name__ == "__main__":
    main()
