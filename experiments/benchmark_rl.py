"""Benchmark a trained PPO policy as a Player through evaluation/runner.py.

    python -m experiments.benchmark_rl runs/rl/<name>/policy_best.pt --mode both --goal milestone --trials 3

The baseline LLM runs (`runs/ladder1-gridworld_7b_react`, `runs/ladder1-gridworld_7b_crystal_harness`)
used task `gridworld-milestone`, max_steps 80, max_decisions 160, 3 trials. `--goal milestone` with the
defaults reproduces those budgets; `--goal all` asks for every milestone (talked, caught, milestone).
The run directory has the same layout as experiments/run.py writes, so the same tables read it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from agents.rl import PPOPlayer
from evaluation.runner import Budgets, run
from experiments.run import code_version, make_environment
from experiments.train_rl import GOALS


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--env", default="gridworld")
    p.add_argument("--mode", required=True)
    p.add_argument("--goal", default="milestone", choices=list(GOALS))
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=80)
    p.add_argument("--max-decisions", type=int, default=160)
    p.add_argument("--sample", action="store_true", help="sample actions instead of taking the most likely one")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--rom", default=None)
    p.add_argument("--state", default=None)
    a = p.parse_args()

    env_spec = {"name": a.env, "mode": a.mode, **({"rom": a.rom, "state": a.state} if a.rom else {})}
    player = PPOPlayer(a.checkpoint, greedy=not a.sample, seed=a.seed)
    if player.encoder.config.mode.value != a.mode:
        raise SystemExit(f"policy was trained in {player.encoder.config.mode.value} mode, not {a.mode}")
    config = {
        "config_file": None,
        "code": code_version(),
        "files": {str(a.checkpoint): hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()},
        "environment": env_spec,
        "model": {"provider": "local-torch", "id": f"ppo:{player.meta['name']}", "checkpoint": str(a.checkpoint), "selected_at": player.meta.get("selected_at")},
        "agent_config": {"name": player.name, "greedy": not a.sample, "seed": a.seed, "trained_goal": player.meta["goal"], "reward": player.meta["reward"]},
    }
    results = run(
        run_dir=a.run_dir,
        env=make_environment(env_spec),
        player=player,
        goal=GOALS[a.goal],
        budgets=Budgets(max_steps=a.max_steps, max_decisions=a.max_decisions),
        trials=a.trials,
        config=config,
    )
    print(json.dumps({"run_dir": str(a.run_dir), "successes": sum(r.success for r in results), "steps": [r.steps for r in results]}))


if __name__ == "__main__":
    main()
