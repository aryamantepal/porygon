"""Build SFT records and PPO start states from an expert play trajectory.

    python -m training.data <trajectory.jsonl> --config experiments/rl40/firered_direct_chain2.json
        [--labels experiments/firered_7b_chain3_crystal_harness_doorkinds_mapped.json]
        [--holdout-from 8334] [--before 25 50 100] [--out runs/rl40/data]

The trajectory's presses are replayed through the adapter built from `--config`, so every
snapshot is what the direct player sees today (adapter version, `door_kinds`, mode), not what
was recorded at play time. `get_progress()` must match the recording at every step, or the
script stops.

Outputs, all under `--out` (runs/ is gitignored):

- `replayed.jsonl`: one line per step, in the trajectory's format, with today's snapshot and the
  goal the player was working on (the first unmet level of the `--labels` chain).
- `sft_train.jsonl`, `sft_heldout.jsonl`: chat records (system, user, assistant) built with the
  direct player's own prompt builder. Dialogue paging is collapsed as in
  `experiments/export_trajectory.py`. A record is held out when its first step is at or after
  `--holdout-from` (by default the first step in the third town). Records whose snapshot says
  input is locked (`environments.roles.input_locked`: busy, or a battle not taking input) are
  dropped unless `--keep-locked`: a press there is lost, so it is not a decision, and a run with
  `runner.auto_wait` never asks the player in those states. Records whose press left the next
  snapshot identical are dropped too, unless `--keep-noops`: a WAIT at an open battle menu, or a
  press at a battle prompt the adapter calls ready while the game still drops input. Such a press
  changes nothing, so its label is not a decision. With `--battle-teacher`, a record at a battle
  menu is relabelled with the first key toward `agents.battle.best_move` (the usable move with the
  highest power times effectiveness), so battle labels follow one rule instead of the expert's
  habits; `summary.json` counts the labels that changed.
- `start_states/*.state` and `start_states.json`: the state `k` steps before each level of the
  `--config` chain was first met, for each `k` in `--before`, with the goal current there.
- `summary.json`: counts, level steps, action distribution and the majority-class baseline.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from agents.battle import best_move
from agents.direct.player import build_prompt
from agents.direct.prompts import SYSTEM
from environments.protocol import Press
from environments.roles import input_locked
from evaluation.goals import Chain, Goal, Level, goal_from_dict, matches
from experiments.export_trajectory import export
from experiments.run import make_environment


def chain_of(config: Path) -> Chain:
    goal = goal_from_dict(json.loads(config.read_text())["goal"])
    return goal if isinstance(goal, Chain) else Chain(goal.task_id, (Level(goal),))


def level_steps(progress: list[dict[str, Any]], chain: Chain) -> list[int | None]:
    """The step after which each level was first met, taking the levels in order."""
    met: list[int | None] = []
    start = 0
    for level in chain.levels:
        step = next((t for t in range(start, len(progress)) if level.goal.is_met(progress[t])), None)
        met.append(step)
        if step is None:
            break
        start = step + 1
    return met + [None] * (len(chain.levels) - len(met))


def current_goal(step: int, chain: Chain, met: list[int | None]) -> Goal | None:
    """The level the player works on during `step`: the first whose milestone comes at or after it."""
    for level, at in zip(chain.levels, met):
        if at is None or step <= at:
            return level.goal
    return None


def snapshot_text(state: dict[str, Any]) -> str:
    """Exactly `agents.common.render_observation` for a structured observation."""
    return "State: " + json.dumps(state, sort_keys=True)


def chat_record(record: dict[str, Any], goal: Goal) -> dict[str, Any]:
    legal = [Press(key) for key in record["legal_actions"]]
    prompt = build_prompt(goal.text, snapshot_text(record["snapshot"]), legal)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": record["action"]},
        ],
        "steps": record["steps"],
        "count": record["count"],
        "task_id": goal.task_id,
        "context": record["snapshot"].get("context"),
    }


def teacher_key(snapshot: dict[str, Any]) -> str | None:
    """At a battle menu, the first key toward the teacher's move; None anywhere else."""
    battle = snapshot.get("battle") or {}
    if snapshot.get("context") != "battle" or battle.get("menu") not in ("action", "move"):
        return None
    move = best_move(battle)
    return move["keys"][0] if move and move.get("keys") else None


def select_records(replayed: list[dict[str, Any]], goals: dict[str, Goal], holdout_from: int, keep_locked: bool = False,
                   keep_noops: bool = False, battle_teacher: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Counter[str]]]:
    """Chat records split into train and held-out, and counts: locked and no-op records dropped, battle labels relabelled.

    A no-op is a record whose press left the next step's snapshot identical to its own.
    """
    by_step = {step["step"]: step["task_id"] for step in replayed}
    before = {step["step"]: step["before"] for step in replayed}
    train, heldout = [], []
    dropped: Counter[str] = Counter()
    noops: Counter[str] = Counter()
    relabeled: Counter[str] = Counter()
    for record in export(replayed):
        task = by_step[record["steps"][0]]
        if task is None:
            continue  # after the last labelled level
        if not keep_locked and input_locked(record["snapshot"]):
            dropped[record["action"]] += 1
            continue
        if not keep_noops and before.get(record["steps"][1] + 1) == record["snapshot"]:
            noops[f'{record["snapshot"].get("context")}:{record["action"]}'] += 1
            continue
        key = teacher_key(record["snapshot"]) if battle_teacher else None
        if key and key != record["action"]:
            relabeled[f'{record["action"]}->{key}'] += 1
            record = {**record, "action": key}
        (heldout if record["steps"][0] >= holdout_from else train).append(chat_record(record, goals[task]))
    return train, heldout, {"dropped_locked": dropped, "dropped_noops": noops, "relabeled": relabeled}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--config", type=Path, required=True, help="run config whose environment and chain the data is for")
    parser.add_argument("--labels", type=Path, default=Path("experiments/firered_7b_chain3_crystal_harness_doorkinds_mapped.json"),
                        help="config whose chain names the goal at every step (it must cover the whole trajectory)")
    parser.add_argument("--holdout-from", type=int, default=8334)
    parser.add_argument("--before", type=int, nargs="+", default=[25, 50, 100])
    parser.add_argument("--out", type=Path, default=Path("runs/rl40/data"))
    parser.add_argument("--keep-locked", action="store_true", help="keep records taken while input was locked")
    parser.add_argument("--keep-noops", action="store_true", help="keep records whose press left the snapshot unchanged")
    parser.add_argument("--battle-teacher", action="store_true", help="label battle-menu records with the first key toward agents.battle.best_move")
    args = parser.parse_args()

    spec = json.loads(args.config.read_text())
    steps = [json.loads(line) for line in args.trajectory.open()]
    recorded = [step["progress"] for step in steps]
    labels = chain_of(args.labels)
    label_met = level_steps(recorded, labels)
    target = chain_of(args.config)
    target_met = level_steps(recorded, target)
    print("label levels met at:", dict(zip((l.goal.task_id for l in labels.levels), label_met)))
    print("target levels met at:", dict(zip((l.goal.task_id for l in target.levels), target_met)))

    # States to cut: after step (m - k); m - k < 0 means the initial state itself.
    cuts: dict[int, list[tuple[str, int]]] = {}
    for level, m in zip(target.levels, target_met):
        if m is None:
            continue
        for k in args.before:
            cuts.setdefault(max(m - k, -1), []).append((level.goal.task_id, k))

    args.out.mkdir(parents=True, exist_ok=True)
    state_dir = args.out / "start_states"
    state_dir.mkdir(exist_ok=True)
    env = make_environment(spec["environment"])
    env.reset()
    legal = [action.key for action in env.legal_actions()]
    starts: list[dict[str, Any]] = []

    def cut(after_step: int) -> None:
        path = state_dir / f"after_{after_step:05d}.state"
        env.save(path)
        goal = current_goal(after_step + 1, target, target_met)
        starts.append({
            "state": str(path), "after_step": after_step, "for_levels": cuts[after_step],
            "goal": {"task_id": goal.task_id, "text": goal.text, "success": dict(goal.success)} if goal else None,
            "progress": dict(env.get_progress()),
        })

    if -1 in cuts:
        cut(-1)
    with (args.out / "replayed.jsonl").open("w") as sink:
        for step in steps:
            before = env.observe().state
            env.step(Press(step["action"]))
            progress = dict(env.get_progress())
            if not matches(step["progress"], progress):  # keys an adapter added since the recording can't differ from it
                raise SystemExit(f"step {step['step']} ({step['action']}): progress {progress} != recorded {step['progress']}")
            goal = current_goal(step["step"], labels, label_met)
            sink.write(json.dumps({
                "step": step["step"], "config": str(args.config), "action": step["action"], "before": before,
                "progress": progress, "legal_actions": legal, "task_id": goal.task_id if goal else None,
            }) + "\n")
            if step["step"] in cuts:
                cut(step["step"])
    (args.out / "start_states.json").write_text(json.dumps(starts, indent=1))

    replayed = [json.loads(line) for line in (args.out / "replayed.jsonl").open()]
    goals = {level.goal.task_id: level.goal for level in labels.levels}
    train, heldout, counts = select_records(replayed, goals, args.holdout_from, args.keep_locked, args.keep_noops, args.battle_teacher)
    for name, records in (("sft_train", train), ("sft_heldout", heldout)):
        with (args.out / f"{name}.jsonl").open("w") as sink:
            sink.writelines(json.dumps(r) + "\n" for r in records)

    train_actions = Counter(r["messages"][-1]["content"] for r in train)
    held_actions = Counter(r["messages"][-1]["content"] for r in heldout)
    majority, _ = train_actions.most_common(1)[0]
    summary = {
        "trajectory_steps": len(steps),
        "label_levels_met": dict(zip((l.goal.task_id for l in labels.levels), label_met)),
        "target_levels_met": dict(zip((l.goal.task_id for l in target.levels), target_met)),
        "train_records": len(train),
        "heldout_records": len(heldout),
        "holdout_from_step": args.holdout_from,
        **{name: dict(count.most_common()) for name, count in counts.items()},
        "train_actions": dict(train_actions.most_common()),
        "heldout_actions": dict(held_actions.most_common()),
        "majority_action": majority,
        "majority_heldout_accuracy": held_actions[majority] / max(len(heldout), 1),
        "start_states": len(starts),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
