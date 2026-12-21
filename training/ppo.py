"""PPO for the direct policy with a turn-level critic, from start states near milestones.

    python -m training.ppo --config experiments/rl40/firered_direct_chain2_rl.json
        --starts runs/rl40/data/start_states.json --init-adapter runs/rl40/sft/sft-r16/adapter
        [--model Qwen/Qwen2.5-7B-Instruct] [--envs 8] [--iters 400] [--eval-every 10]
        [--patience 3] [--max-hours 20] [--name ppo]

Follows Odysseus (arXiv 2605.00347), which found critic-free GRPO / Reinforce++ unstable past
~100 turns and PPO with a lightweight turn-level critic plus positive-advantage filtering stable:

- One decision is one turn: the direct player's request (same prompt builder and parser), and
  one press. The policy's log-probability of a turn is the sum over its reply tokens.
- Reward per turn: `evaluation.reward.ProgressReward` for the state's goal (sparse), plus
  `evaluation.reward.NoveltyReward` for a progress signature not seen before in the episode
  (dense; signatures and weights from --novelty, by default a new (map, x, y) tile and a new map).
- Critic: a small MLP on the policy's last-layer hidden state at the end of the prompt,
  detached, so it costs no extra forward pass and never moves the policy.
- Advantages: GAE over turns, from the critic's values. Only turns with positive advantage
  enter the policy loss; the critic fits returns on every turn.
- Update: `--ppo-epochs` passes of the clipped PPO objective over minibatches of turns.

Each iteration plays `--envs` episodes in lockstep from one or more start states (`--states-per-iter`;
envs are split between them), each to its goal or its horizon (`--horizon-factor` x the k the
state was cut at, at least `--min-horizon`, capped by the level's `max_steps`).
Every `--eval-every` iterations each start state is played once greedily (the emulator is
deterministic, so one episode is exact). Training stops when the mean greedy progress return
(the sparse part only, the thing being measured) has not risen for `--patience` evaluations in
a row, or at `--max-hours`.

Writes runs/rl40/ppo/<name>/: config.json, metrics.jsonl, evals.jsonl, episodes.jsonl, and
adapters best/, last/, eval-<iter>/ (plus critic.pt beside each). Training code lives here,
outside agents/; the player is unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from agents.common import parse_action, render_observation
from agents.direct.player import build_prompt
from agents.direct.prompts import SYSTEM
from evaluation.goals import Chain, Goal, goal_from_dict
from evaluation.reward import NoveltyReward, ProgressReward
from experiments.run import make_environment
from training.sft import LORA_TARGETS, device


@dataclass(frozen=True)
class Start:
    state: Path
    goal: Goal
    k: int  # steps Claude needed from here to the milestone (the largest, if one state serves several)
    horizon: int


@dataclass
class Turn:
    prompt: list[int]
    reply: list[int]
    hidden: torch.Tensor  # policy's last-layer state at the end of the prompt (cpu, float32)
    reward: float = 0.0
    value: float = 0.0
    advantage: float = 0.0
    ret: float = 0.0
    old_logp: float = 0.0


@dataclass
class Episode:
    start: Start
    turns: list[Turn] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    progress_return: float = 0.0  # the sparse goal reward alone
    novelty_return: float = 0.0
    invalid: int = 0
    met: bool = False


def load_starts(path: Path, chain: Chain, factor: float, minimum: int) -> list[Start]:
    budgets = {level.goal.task_id: level.max_steps for level in chain.levels}
    starts = []
    for item in json.loads(path.read_text()):
        if item["goal"] is None:
            continue
        goal = Goal(item["goal"]["task_id"], item["goal"]["text"], item["goal"]["success"])
        k = max(k for _, k in item["for_levels"])
        horizon = max(minimum, int(factor * k))
        if budgets.get(goal.task_id):
            horizon = min(horizon, budgets[goal.task_id])
        starts.append(Start(Path(item["state"]), goal, k, horizon))
    return starts


def parse_novelty(items: list[str]) -> tuple[dict[str, tuple[str, ...]], dict[str, float]]:
    """'tile=map,x,y:0.02' -> signatures {'tile': ('map','x','y')}, weights {'tile': 0.02}."""
    signatures, weights = {}, {}
    for item in items:
        name, _, rest = item.partition("=")
        keys, _, weight = rest.partition(":")
        signatures[name] = tuple(keys.split(","))
        weights[name] = float(weight)
    return signatures, weights


class Critic(nn.Module):
    def __init__(self, width: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h).squeeze(-1)


class Policy:
    """The LoRA model: samples replies (with the prompt's last hidden state) and scores replies."""

    def __init__(self, args: argparse.Namespace, dev: torch.device) -> None:
        self.dev = dev
        self.dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(args.model)
        self.tokenizer.pad_token = self.tokenizer.pad_token or self.tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(args.model, dtype=self.dtype).to(dev)
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
        if args.init_adapter:
            self.model = PeftModel.from_pretrained(base, args.init_adapter, is_trainable=True)
        else:
            self.model = get_peft_model(base, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
        self.width = base.config.hidden_size
        self.stops = {self.tokenizer.eos_token_id, *self.tokenizer("<|im_end|>", add_special_tokens=False)["input_ids"]}

    def prompt_ids(self, user: str) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def _padded(self, rows: list[list[int]], left: bool) -> tuple[torch.Tensor, torch.Tensor]:
        width = max(map(len, rows))
        pad = self.tokenizer.pad_token_id
        ids = [([pad] * (width - len(r)) + r) if left else (r + [pad] * (width - len(r))) for r in rows]
        mask = [([0] * (width - len(r)) + [1] * len(r)) if left else ([1] * len(r) + [0] * (width - len(r))) for r in rows]
        return torch.tensor(ids, device=self.dev), torch.tensor(mask, device=self.dev)

    @torch.no_grad()
    def sample(self, prompts: list[list[int]], temperature: float, max_new_tokens: int) -> tuple[list[list[int]], torch.Tensor]:
        self.model.eval()
        ids, mask = self._padded(prompts, left=True)
        with torch.autocast(self.dev.type, dtype=self.dtype, enabled=self.dev.type == "cuda"):
            out = self.model.generate(
                input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, use_cache=True,
                do_sample=temperature > 0, temperature=temperature if temperature > 0 else None, top_p=1.0,
                pad_token_id=self.tokenizer.pad_token_id, return_dict_in_generate=True, output_hidden_states=True,
            )
        self.model.train()
        hidden = out.hidden_states[0][-1][:, -1, :].float().cpu()  # prompt pass, last layer, last prompt token
        replies = []
        for row in out.sequences[:, ids.shape[1]:].tolist():
            reply = []
            for token in row:
                reply.append(token)
                if token in self.stops:
                    break
            replies.append(reply)
        return replies, hidden

    def text(self, reply: list[int]) -> str:
        return self.tokenizer.decode(reply, skip_special_tokens=True)

    def logp(self, items: list[tuple[list[int], list[int]]]) -> torch.Tensor:
        """Sum of the reply tokens' log-probabilities given the prompt, one value per turn (with grad)."""
        ids, mask = self._padded([p + r for p, r in items], left=False)
        target = torch.zeros_like(mask, dtype=torch.bool)
        for row, (p, r) in enumerate(items):
            target[row, len(p): len(p) + len(r)] = True
        with torch.autocast(self.dev.type, dtype=self.dtype, enabled=self.dev.type == "cuda"):
            logits = self.model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        token_logp = torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
        return (token_logp * target[:, 1:]).sum(-1)


def play(policy: Policy, envs: list, starts: list[Start], novelty: tuple[dict, dict], temperature: float, max_new_tokens: int) -> list[Episode]:
    """One episode per env (env i plays starts[i]), stepped in lockstep with batched sampling."""
    episodes = [Episode(start) for start in starts]
    progress_rewards = [ProgressReward(start.goal) for start in starts]
    bonuses = [NoveltyReward(*novelty) for _ in starts]
    for env, start, bonus in zip(envs, starts, bonuses):
        env.config = replace(env.config, initial_state=start.state)
        env.reset()
        bonus.reset(dict(env.get_progress()))
    legal = list(envs[0].legal_actions())
    live = [i for i in range(len(starts))]
    for t in range(max(s.horizon for s in starts)):
        live = [i for i in live if t < starts[i].horizon]
        if not live:
            break
        prompts = []
        for i in live:
            snapshot, _ = render_observation(envs[i].observe())
            prompts.append(policy.prompt_ids(build_prompt(starts[i].goal.text, snapshot, legal)))
        replies, hidden = policy.sample(prompts, temperature, max_new_tokens)
        still = []
        for row, (i, prompt, reply) in enumerate(zip(live, prompts, replies)):
            episode, env = episodes[i], envs[i]
            action = parse_action(policy.text(reply), legal, require_label=False)
            before = dict(env.get_progress())
            if action is None:
                episode.invalid += 1  # no press, as in the runner; it still uses a turn of the horizon
                episode.actions.append("<invalid>")
                after = before
            else:
                env.step(action)
                episode.actions.append(action.key)
                after = dict(env.get_progress())
            outcome = progress_rewards[i](before, after)
            bonus, _ = bonuses[i](after)
            episode.turns.append(Turn(prompt, reply, hidden[row], reward=outcome.total + bonus))
            episode.progress_return += outcome.total
            episode.novelty_return += bonus
            if outcome.goal_met:
                episode.met = True
            else:
                still.append(i)
        live = still
    return episodes


def assign_advantages(episodes: list[Episode], critic: Critic, gamma: float, lam: float) -> None:
    """GAE over each episode's turns. An episode that met its goal is terminal; one cut at its horizon bootstraps."""
    with torch.no_grad():
        for episode in episodes:
            values = critic(torch.stack([t.hidden for t in episode.turns]).to(next(critic.parameters()).device)).cpu().tolist()
            # after the last turn: 0 if the goal was met (terminal), else the last turn's own value
            # (the state after the cut is not encoded, so this is the nearest estimate)
            last = 0.0 if episode.met else values[-1]
            gae = 0.0
            for index in reversed(range(len(episode.turns))):
                turn = episode.turns[index]
                turn.value = values[index]
                next_value = last if index == len(episode.turns) - 1 else values[index + 1]
                delta = turn.reward + gamma * next_value - turn.value
                gae = delta + gamma * lam * gae
                turn.advantage = gae
                turn.ret = gae + turn.value


def update(policy: Policy, critic: Critic, optimizer, critic_optimizer, episodes: list[Episode], args: argparse.Namespace,
           rng: random.Random) -> dict[str, float]:
    turns = [t for e in episodes for t in e.turns]
    # critic: fit returns on every turn
    dev = next(critic.parameters()).device
    hidden = torch.stack([t.hidden for t in turns]).to(dev)
    returns = torch.tensor([t.ret for t in turns], device=dev)
    critic_loss = torch.tensor(0.0)
    for _ in range(args.critic_epochs):
        critic_optimizer.zero_grad(set_to_none=True)
        critic_loss = nn.functional.mse_loss(critic(hidden), returns)
        critic_loss.backward()
        critic_optimizer.step()

    # policy: positive-advantage turns only, normalised by their spread
    positive = [t for t in turns if t.advantage > 0]
    if len(positive) > args.max_turns_per_update:
        positive = rng.sample(positive, args.max_turns_per_update)
    stats = {"turns": len(turns), "positive_turns": len(positive), "critic_loss": critic_loss.item(),
             "mean_advantage": sum(t.advantage for t in turns) / len(turns)}
    if not positive:
        return {**stats, "policy_loss": 0.0, "clip_fraction": 0.0}
    scale = max(1e-6, float(torch.tensor([t.advantage for t in positive]).std().nan_to_num(1.0))) if len(positive) > 1 else 1.0
    with torch.no_grad():
        for start in range(0, len(positive), args.micro):
            chunk = positive[start:start + args.micro]
            for turn, value in zip(chunk, policy.logp([(t.prompt, t.reply) for t in chunk]).tolist()):
                turn.old_logp = value
    total, clipped, count = 0.0, 0, 0
    for _ in range(args.ppo_epochs):
        rng.shuffle(positive)
        for start in range(0, len(positive), args.minibatch):
            batch = positive[start:start + args.minibatch]
            optimizer.zero_grad(set_to_none=True)
            for m in range(0, len(batch), args.micro):
                chunk = batch[m:m + args.micro]
                logp = policy.logp([(t.prompt, t.reply) for t in chunk])
                old = torch.tensor([t.old_logp for t in chunk], device=logp.device)
                adv = torch.tensor([t.advantage / scale for t in chunk], device=logp.device)
                ratio = torch.exp(logp - old)
                loss = -torch.min(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv).sum() / len(batch)
                loss.backward()
                total += loss.item()
                clipped += int(((ratio - 1).abs() > args.clip).sum())
                count += len(chunk)
            torch.nn.utils.clip_grad_norm_([q for q in policy.model.parameters() if q.requires_grad], 1.0)
            optimizer.step()
    return {**stats, "policy_loss": total, "clip_fraction": clipped / max(1, count)}


def evaluate(policy: Policy, envs: list, starts: list[Start], novelty, max_new_tokens: int) -> dict[str, Any]:
    results = []
    for offset in range(0, len(starts), len(envs)):
        chunk = starts[offset:offset + len(envs)]
        for start, episode in zip(chunk, play(policy, envs[:len(chunk)], chunk, novelty, 0.0, max_new_tokens)):
            results.append({"state": str(start.state), "task_id": start.goal.task_id, "k": start.k, "progress_return": episode.progress_return,
                            "novelty_return": episode.novelty_return, "met": episode.met, "steps": len(episode.actions), "invalid": episode.invalid})
    return {"mean_progress_return": sum(r["progress_return"] for r in results) / len(results),
            "success": sum(r["met"] for r in results) / len(results), "results": results}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="run config: its environment and chain (for level budgets)")
    p.add_argument("--starts", type=Path, default=Path("runs/rl40/data/start_states.json"))
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--init-adapter", type=Path, help="SFT adapter to start from")
    p.add_argument("--rank", type=int, default=16, help="LoRA rank when starting without an adapter")
    p.add_argument("--name", default="ppo")
    p.add_argument("--envs", type=int, default=8, help="episodes per iteration, played in lockstep")
    p.add_argument("--states-per-iter", type=int, default=2)
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--novelty", action="append", default=None, metavar="NAME=KEY,KEY:WEIGHT",
                   help="dense bonus for a new progress signature; default tile=map,x,y:0.02 and map=map:0.2")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--critic-lr", type=float, default=1e-3)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--critic-epochs", type=int, default=20)
    p.add_argument("--minibatch", type=int, default=64)
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--max-turns-per-update", type=int, default=512)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=6)
    p.add_argument("--horizon-factor", type=float, default=2.0)
    p.add_argument("--min-horizon", type=int, default=30)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--max-hours", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("runs/rl40/ppo"))
    args = p.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    spec = json.loads(args.config.read_text())
    chain = goal_from_dict(spec["goal"])
    if not isinstance(chain, Chain):
        raise SystemExit("--config must hold a chain goal")
    starts = load_starts(args.starts, chain, args.horizon_factor, args.min_horizon)
    novelty = parse_novelty(args.novelty if args.novelty is not None else ["tile=map,x,y:0.02", "map=map:0.2"])
    run_dir = args.out / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = device()
    policy = Policy(args, dev)
    critic = Critic(policy.width).to(dev)
    optimizer = torch.optim.AdamW([q for q in policy.model.parameters() if q.requires_grad], lr=args.lr, weight_decay=0.0)
    critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr)
    envs = [make_environment(spec["environment"]) for _ in range(args.envs)]
    config = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "device": dev.type,
              "environment": spec["environment"],
              "reward": {"progress": "evaluation.reward.ProgressReward(per_key=1, completion=1, step_cost=0)",
                         "novelty": NoveltyReward(*novelty).to_dict()},
              "starts": [{"state": str(s.state), "task_id": s.goal.task_id, "k": s.k, "horizon": s.horizon} for s in starts]}
    (run_dir / "config.json").write_text(json.dumps(config, indent=1))

    started = time.time()
    best, flat = -math.inf, 0

    def save(path: Path) -> None:
        policy.model.save_pretrained(path)
        torch.save(critic.state_dict(), path / "critic.pt")

    def checkpoint(iteration: int) -> bool:
        """Evaluate greedily, save, and say whether to stop."""
        nonlocal best, flat
        result = evaluate(policy, envs, starts, novelty, args.max_new_tokens)
        result.update(iter=iteration, elapsed_h=(time.time() - started) / 3600)
        with (run_dir / "evals.jsonl").open("a") as log:
            log.write(json.dumps(result) + "\n")
        save(run_dir / f"eval-{iteration:04d}")
        print(f"eval iter {iteration}: mean progress return {result['mean_progress_return']:.3f}, success {result['success']:.2f}")
        if result["mean_progress_return"] > best:
            best, flat = result["mean_progress_return"], 0
            save(run_dir / "best")
        else:
            flat += 1
        return flat >= args.patience

    stop = checkpoint(0)
    with (run_dir / "metrics.jsonl").open("a") as metrics, (run_dir / "episodes.jsonl").open("a") as episodes_log:
        for iteration in tqdm(range(1, args.iters + 1), desc="ppo"):
            if stop or time.time() - started > args.max_hours * 3600:
                break
            chosen = rng.sample(starts, min(args.states_per_iter, len(starts)))
            assignment = [chosen[i % len(chosen)] for i in range(args.envs)]
            episodes = play(policy, envs, assignment, novelty, args.temperature, args.max_new_tokens)
            assign_advantages(episodes, critic, args.gamma, args.lam)
            stats = update(policy, critic, optimizer, critic_optimizer, episodes, args, rng)
            for e in episodes:
                episodes_log.write(json.dumps({"iter": iteration, "state": str(e.start.state), "task_id": e.start.goal.task_id,
                                               "progress_return": e.progress_return, "novelty_return": e.novelty_return, "met": e.met,
                                               "steps": len(e.actions), "invalid": e.invalid,
                                               "actions": "".join(a[0] if a != "<invalid>" else "?" for a in e.actions)}) + "\n")
            row = {"iter": iteration, "elapsed_h": (time.time() - started) / 3600,
                   "mean_progress_return": sum(e.progress_return for e in episodes) / len(episodes),
                   "mean_novelty_return": sum(e.novelty_return for e in episodes) / len(episodes),
                   "success": sum(e.met for e in episodes) / len(episodes),
                   "invalid_rate": sum(e.invalid for e in episodes) / max(1, sum(len(e.actions) for e in episodes)), **stats}
            metrics.write(json.dumps(row) + "\n")
            metrics.flush()
            episodes_log.flush()
            if not math.isfinite(row["critic_loss"]) or not math.isfinite(row["policy_loss"]):
                raise SystemExit(f"non-finite loss at iteration {iteration}")
            if iteration % args.eval_every == 0:
                stop = checkpoint(iteration)
    save(run_dir / "last")
    print(f"done after {(time.time() - started) / 3600:.2f} h; best mean greedy progress return {best:.3f}")


if __name__ == "__main__":
    main()
