"""Battle decisions played by a scripted teacher, as SFT records in the direct player's format.

    python -m training.battle_data runs/claude-play/main/trajectory.jsonl --variants 8 --out runs/rl40/battle_data

Claude's play rarely leaves the move menu's first slot (675 of 759 move-menu presses in the
training split are A on the first move), so its battle labels cover almost none of the states a
policy reaches when it picks a different move. This replays the trajectory once, saves the state
at the first menu of every battle Claude fought, and then plays each battle `--variants` times with
the teacher (`agents.battle.best_move`), recording its key at every battle menu along its own path.

Each variant first lets a random number of frames pass with WAIT (the game's RNG advances every
frame, so damage, crits and the opponent's moves differ). In the battle it presses WAIT while
`input_locked`, A at messages, and the teacher's planned keys at the action and move menus. A press
that leaves the snapshot unchanged is retried with A and never recorded (#86: the adapter's
`input_ready` is wrong at some battle messages). A variant ends when the battle does, or after
`--battle-steps`.

Writes, under `--out`: `states/` (one state per battle), `battles.json` (step, goal, outcome
counts), `battle_train.jsonl` and `battle_heldout.jsonl` (chat records, split at `--holdout-from`
by the battle's trajectory step, like `training.data`), and `summary.json`.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from agents.battle import best_move
from environments.protocol import Press
from environments.roles import input_locked
from experiments.run import make_environment
from training.data import chain_of, chat_record, current_goal, level_steps

MENUS = ("action", "move")


def at_menu(state: dict[str, Any]) -> bool:
    return state.get("context") == "battle" and (state.get("battle") or {}).get("menu") in MENUS


def cut_battles(env, steps: list[dict[str, Any]], state_dir: Path) -> list[dict[str, Any]]:
    """Replay the trajectory; save the state at the first menu of each battle."""
    env.reset()
    battles, in_battle, saved = [], False, False
    for step in steps:
        state = env.observe().state
        if state.get("context") == "battle":
            if not in_battle:
                in_battle, saved = True, False
            if not saved and at_menu(state):
                path = state_dir / f"battle_{step['step']:05d}.state"
                env.save(path)
                battles.append({"step": step["step"], "state": str(path), "opponent": (state["battle"].get("opponent") or {}).get("name")})
                saved = True
        elif state.get("context") not in ("busy",):
            in_battle = False
        env.step(Press(step["action"]))
    return battles


def play(env, state_path: str, waits: int, max_steps: int) -> tuple[list[tuple[dict[str, Any], str]], str]:
    """One teacher-played battle from a saved menu state: the recorded (snapshot, key) pairs and how it ended."""
    env.load(Path(state_path))
    for _ in range(waits):
        env.step(Press("WAIT"))
    decisions: list[tuple[dict[str, Any], str]] = []
    queue: list[str] = []
    prev, last = None, {}
    for _ in range(max_steps):
        state = env.observe().state
        if state.get("context") not in ("battle", "busy"):
            # a loss heals the party in a Pokémon Center, so judge from the last battle snapshot
            opponent, active = last.get("opponent") or {}, last.get("active") or {}
            return decisions, "won" if opponent.get("hp") == 0 else "lost" if active.get("hp") == 0 else "ended"
        if state.get("battle"):
            last = state["battle"]
        stuck = state == prev
        prev = state
        record = False
        if stuck:
            queue, key = [], "A"
        elif queue:
            key, record = queue.pop(0), at_menu(state)
        elif input_locked(state):
            key = "WAIT"
        elif at_menu(state):
            move = best_move(state["battle"])
            queue = list(move["keys"]) if move and move.get("keys") else ["A"]
            key, record = queue.pop(0), True
        else:
            key = "A"
        env.step(Press(key))
        if record and env.observe().state != state:
            decisions.append((state, key))
    return decisions, "timeout"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--config", type=Path, default=Path("experiments/rl40/firered_direct_chain2_base.json"))
    parser.add_argument("--labels", type=Path, default=Path("experiments/firered_7b_chain3_crystal_harness_doorkinds_mapped.json"))
    parser.add_argument("--variants", type=int, default=8)
    parser.add_argument("--max-waits", type=int, default=120)
    parser.add_argument("--battle-steps", type=int, default=1500)
    parser.add_argument("--holdout-from", type=int, default=8334)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/rl40/battle_data"))
    args = parser.parse_args()

    spec = json.loads(args.config.read_text())
    steps = [json.loads(line) for line in args.trajectory.open()]
    labels = chain_of(args.labels)
    met = level_steps([step["progress"] for step in steps], labels)
    env = make_environment(spec["environment"])
    legal = [action.key for action in env.legal_actions()]
    state_dir = args.out / "states"
    state_dir.mkdir(parents=True, exist_ok=True)

    battles = cut_battles(env, steps, state_dir)
    print(f"{len(battles)} battles cut", flush=True)
    rng = random.Random(args.seed)
    keys: Counter[str] = Counter()
    counts = {"battle_train": 0, "battle_heldout": 0}
    with (args.out / "battle_train.jsonl").open("w") as train, (args.out / "battle_heldout.jsonl").open("w") as heldout:
        for battle in battles:
            goal = current_goal(battle["step"], labels, met)
            if goal is None:
                continue
            battle["goal"] = goal.task_id
            outcomes: Counter[str] = Counter()
            sink, name = (heldout, "battle_heldout") if battle["step"] >= args.holdout_from else (train, "battle_train")
            for variant in range(args.variants):
                decisions, outcome = play(env, battle["state"], rng.randint(0, args.max_waits), args.battle_steps)
                outcomes[outcome] += 1
                for i, (state, key) in enumerate(decisions):
                    record = {"snapshot": state, "legal_actions": legal, "action": key, "steps": [battle["step"], battle["step"]], "count": 1}
                    sink.write(json.dumps({**chat_record(record, goal), "variant": variant, "decision": i}) + "\n")
                    counts[name] += 1
                    keys[key] += 1
            battle["outcomes"] = dict(outcomes)
            print(battle["step"], battle["opponent"], dict(outcomes), flush=True)
    (args.out / "battles.json").write_text(json.dumps(battles, indent=1))
    summary = {"battles": len(battles), "variants": args.variants, **counts, "keys": dict(keys.most_common()),
               "outcomes": dict(sum((Counter(b.get("outcomes", {})) for b in battles), Counter()))}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
