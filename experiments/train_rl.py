"""Train a pure-RL PPO policy (optionally with RND curiosity) on an environment through the gym wrapper.

    python -m experiments.train_rl --env gridworld --mode both --steps 1000000 --seed 0 [--rnd]

Writes runs/rl/<name>/ (gitignored): config.json, metrics.jsonl (one line per update),
policy_best.pt (best greedy evaluation), policy_final.pt.

The rollout loop follows CleanRL's ppo.py / ppo_rnd_envpool.py. Reward is the progress delta
from evaluation/reward.py; RND adds a non-episodic intrinsic stream (see agents/rl/ppo.py).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn, optim
from tqdm import tqdm

from agents.rl.encoding import EncoderConfig, ObservationEncoder
from agents.rl.ppo import RND, ActorCritic, DiscountedReturn, RunningMeanStd, gae
from environments.protocol import ObservationMode
from evaluation.goals import Goal
from evaluation.gym_env import EnvironmentGym, make_factory
from evaluation.reward import ProgressReward
from experiments.run import make_environment

GOALS = {
    "all": Goal("gridworld-all", "Talk to the person, catch the creature, and reach the milestone.", {"talked": True, "caught": True, "milestone": True}),
    "milestone": Goal("gridworld-milestone", "Reach the milestone in town.", {"milestone": True}),
    "downstairs": Goal("firered-downstairs", "Leave your bedroom by going down the stairs.", {"map": [4, 0]}),
}


def env_spec(a: argparse.Namespace) -> dict:
    """The environment block experiments/run.py reads; FireRed also needs its ROM and start state."""
    spec = {"name": a.env, "mode": a.mode}
    if a.rom:
        spec.update(rom=a.rom, state=a.state)
    return spec


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="gridworld")
    p.add_argument("--mode", default="both", choices=[m.value for m in ObservationMode])
    p.add_argument("--goal", default="all", choices=list(GOALS))
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rnd", action="store_true")
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--episode-steps", type=int, default=128)
    p.add_argument("--history", type=int, default=8)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gamma-int", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--vf", type=float, default=0.5)
    p.add_argument("--ext-coef", type=float, default=2.0)
    p.add_argument("--int-coef", type=float, default=1.0)
    p.add_argument("--step-cost", type=float, default=0.01)
    p.add_argument("--rom", default=None)
    p.add_argument("--state", default=None)
    p.add_argument("--frame-size", type=int, nargs=2, default=[48, 72], metavar=("H", "W"))
    p.add_argument("--frame-pool", type=int, default=8)
    p.add_argument("--state-dim", type=int, default=256)
    p.add_argument("--async-envs", action="store_true", help="one process per env copy (for slow emulators)")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=5, help="updates between greedy evaluations")
    p.add_argument("--stop-after-clears", type=int, default=0, help="stop after this many consecutive greedy clears (0 = never)")
    p.add_argument("--name", default=None)
    p.add_argument("--out", default="runs/rl")
    return p.parse_args()


def greedy_eval(env: EnvironmentGym, net: ActorCritic) -> dict:
    obs, _ = env.reset()
    total, progress, steps = 0.0, {}, 0
    for steps in range(1, env.max_episode_steps + 1):
        with torch.no_grad():
            logits = net(torch.as_tensor(obs).unsqueeze(0))[0]
        obs, reward, terminated, truncated, info = env.step(int(logits.argmax()))
        total, progress = total + reward, info["progress"]
        if terminated or truncated:
            break
    success = env.reward.goal.success
    return {"eval_return": total, "eval_steps": steps, "eval_success": env.reward.goal.is_met(progress), **{f"eval_{k}": _matches(progress.get(k), v) for k, v in success.items()}}


def _matches(value, target) -> bool:
    """Whether one progress value equals the goal's target (vector infos may hand back arrays for lists)."""
    return bool(list(value) == list(target)) if isinstance(target, list) and value is not None else bool(value == target)


def main() -> None:
    a = parse()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    goal = GOALS[a.goal]
    name = a.name or f"{a.env}_{a.mode}_{a.goal}_{'ppo_rnd' if a.rnd else 'ppo'}_s{a.seed}"
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=False)
    spec = env_spec(a)
    reward = ProgressReward(goal, per_key=1.0, completion=1.0, step_cost=a.step_cost)
    n_actions = len(make_environment(spec).legal_actions())
    enc_config = EncoderConfig(mode=ObservationMode(a.mode), n_actions=n_actions, history=a.history,
                               frame_size=tuple(a.frame_size), frame_pool=a.frame_pool, state_dim=a.state_dim)
    thunk = make_factory(lambda: make_environment(spec), reward, lambda env: ObservationEncoder(enc_config), a.episode_steps)
    vector = gym.vector.AsyncVectorEnv if a.async_envs else gym.vector.SyncVectorEnv
    envs = vector([thunk for _ in range(a.num_envs)], autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    eval_env = thunk()
    actions = [asdict(x) for x in eval_env.actions]
    obs_size = eval_env.observation_space.shape[0]
    net = ActorCritic(obs_size, n_actions, a.hidden)
    rnd = RND(obs_size) if a.rnd else None
    params = list(net.parameters()) + (list(rnd.predictor.parameters()) if rnd else [])
    optimizer = optim.Adam(params, lr=a.lr, eps=1e-5)
    obs_rms, int_rms, int_ret = RunningMeanStd((obs_size,)), RunningMeanStd(), DiscountedReturn(a.gamma_int)

    config = {**vars(a), "name": name, "goal": {"task_id": goal.task_id, "text": goal.text, "success": dict(goal.success)},
              "reward": reward.to_dict(), "encoder": enc_config.to_dict(), "obs_size": obs_size, "actions": actions}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    T, N = a.rollout, a.num_envs
    buf_obs = np.zeros((T, N, obs_size), np.float32)
    buf_act, buf_logp = np.zeros((T, N), np.int64), np.zeros((T, N), np.float32)
    buf_rew, buf_done = np.zeros((T, N), np.float32), np.zeros((T, N), np.float32)
    buf_vext, buf_vint, buf_rint = (np.zeros((T, N), np.float32) for _ in range(3))
    obs, _ = envs.reset(seed=a.seed)
    done = np.zeros(N, np.float32)
    updates = a.steps // (T * N)
    best, clears_in_a_row, global_step, started = None, 0, 0, time.time()
    first_clear_step = None
    episodes: list[dict] = []
    keys = list(goal.success)

    def save(path: Path, meta: dict) -> None:
        torch.save({"model": net.state_dict(), "encoder": enc_config.to_dict(), "actions": actions, "hidden": a.hidden,
                    "meta": {"rnd": a.rnd, "goal": config["goal"], "reward": config["reward"], "name": name, **meta}}, path)

    with (out / "metrics.jsonl").open("w") as log:
        for update in tqdm(range(1, updates + 1), desc=name):
            for t in range(T):
                buf_obs[t], buf_done[t] = obs, done
                with torch.no_grad():
                    logits, vext, vint = net(torch.as_tensor(obs))
                    dist = torch.distributions.Categorical(logits=logits)
                    action = dist.sample()
                buf_act[t], buf_logp[t] = action.numpy(), dist.log_prob(action).numpy()
                buf_vext[t], buf_vint[t] = vext.numpy(), vint.numpy()
                next_obs, rew, term, trunc, info = envs.step(action.numpy())
                global_step += N
                buf_rew[t] = rew
                if rnd is not None:
                    # intrinsic reward for the transition, judged on the observation it led to
                    # (the final observation when an episode just ended)
                    seen = next_obs.copy()
                    ended = np.logical_or(term, trunc)
                    if ended.any() and "final_obs" in info:
                        for i in np.flatnonzero(ended):
                            seen[i] = info["final_obs"][i]
                    with torch.no_grad():
                        buf_rint[t] = rnd.error(torch.as_tensor(obs_rms.normalize(seen))).numpy()
                for i in np.flatnonzero(np.logical_or(term, trunc)):
                    final = info["final_info"]
                    progress = final["progress"]  # vector info: one array per progress key
                    episodes.append({"success": bool(final["goal_met"][i]), **{k: _matches(progress[k][i], goal.success[k]) for k in keys}})
                    if final["goal_met"][i] and first_clear_step is None:
                        first_clear_step = global_step
                obs, done = next_obs, np.logical_or(term, trunc).astype(np.float32)

            with torch.no_grad():
                _, next_vext, next_vint = net(torch.as_tensor(obs))
            adv_ext = gae(buf_rew, buf_vext, next_vext.numpy(), buf_done, done, a.gamma, a.lam)
            ret_ext = adv_ext + buf_vext
            advantages, ret_int = adv_ext, np.zeros_like(adv_ext)
            if rnd is not None:
                returns = np.array([int_ret.update(buf_rint[t]) for t in range(T)])
                int_rms.update(returns.reshape(-1))
                rint = buf_rint / np.sqrt(int_rms.var + 1e-8)
                zeros = np.zeros_like(buf_done)
                adv_int = gae(rint, buf_vint, next_vint.numpy(), zeros, np.zeros(N, np.float32), a.gamma_int, a.lam)
                ret_int = adv_int + buf_vint
                advantages = a.ext_coef * adv_ext + a.int_coef * adv_int
                obs_rms.update(buf_obs.reshape(-1, obs_size))

            b_obs = torch.as_tensor(buf_obs.reshape(-1, obs_size))
            b_obs_norm = torch.as_tensor(obs_rms.normalize(buf_obs.reshape(-1, obs_size))) if rnd else None
            b_act, b_logp = torch.as_tensor(buf_act.reshape(-1)), torch.as_tensor(buf_logp.reshape(-1))
            b_adv = torch.as_tensor(advantages.reshape(-1))
            b_rext, b_rint = torch.as_tensor(ret_ext.reshape(-1)), torch.as_tensor(ret_int.reshape(-1))
            batch, mb = T * N, (T * N) // a.minibatches
            stats = []
            for _ in range(a.epochs):
                order = torch.randperm(batch)
                for start in range(0, batch, mb):
                    idx = order[start : start + mb]
                    logits, vext, vint = net(b_obs[idx])
                    dist = torch.distributions.Categorical(logits=logits)
                    ratio = (dist.log_prob(b_act[idx]) - b_logp[idx]).exp()
                    adv = b_adv[idx]
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                    pg = torch.max(-adv * ratio, -adv * ratio.clamp(1 - a.clip, 1 + a.clip)).mean()
                    v_loss = 0.5 * (vext - b_rext[idx]).pow(2).mean()
                    if rnd is not None:
                        v_loss = v_loss + 0.5 * (vint - b_rint[idx]).pow(2).mean()
                    entropy = dist.entropy().mean()
                    loss = pg - a.ent * entropy + a.vf * v_loss
                    rnd_loss = torch.zeros(())
                    if rnd is not None:
                        rnd_loss = rnd.error(b_obs_norm[idx]).mean()
                        loss = loss + rnd_loss
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(params, 0.5)
                    optimizer.step()
                    stats.append((pg.item(), v_loss.item(), entropy.item(), rnd_loss.item()))

            recent = episodes[-200:]
            row = {
                "update": update, "global_step": global_step, "seconds": round(time.time() - started, 1),
                "episodes": len(episodes),
                "train_success_rate": float(np.mean([e["success"] for e in recent])) if recent else 0.0,
                **{f"train_{k}_rate": float(np.mean([e[k] for e in recent])) if recent else 0.0 for k in keys},
                "pg_loss": float(np.mean([s[0] for s in stats])), "v_loss": float(np.mean([s[1] for s in stats])),
                "entropy": float(np.mean([s[2] for s in stats])), "rnd_loss": float(np.mean([s[3] for s in stats])),
                "intrinsic_mean": float(buf_rint.mean()) if rnd else 0.0, "first_clear_step": first_clear_step,
            }
            if update % a.eval_every == 0 or update == updates:
                row.update(greedy_eval(eval_env, net))
                if row["eval_success"]:
                    clears_in_a_row += 1
                    if best is None or row["eval_steps"] < best["eval_steps"]:
                        best = {"eval_steps": row["eval_steps"], "global_step": global_step, "update": update}
                        save(out / "policy_best.pt", {"selected_at": best})
                else:
                    clears_in_a_row = 0
            log.write(json.dumps(row) + "\n")
            log.flush()
            if a.stop_after_clears and clears_in_a_row >= a.stop_after_clears:
                break
    save(out / "policy_final.pt", {"selected_at": {"global_step": global_step, "update": update, "final": True}})
    (out / "result.json").write_text(json.dumps({"name": name, "best": best, "first_clear_step": first_clear_step, "global_step": global_step, "seconds": round(time.time() - started, 1)}, indent=2) + "\n")
    print(json.dumps({"name": name, "best": best, "first_clear_step": first_clear_step, "global_step": global_step}))


if __name__ == "__main__":
    main()
