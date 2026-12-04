"""GRPO for the direct policy, from start states near milestones, with the progress reward.

    python -m training.grpo --config experiments/rl40/firered_direct_chain2_sft.json
        --starts runs/rl40/data/start_states.json --init-adapter runs/rl40/sft/sft-r16/adapter
        [--model Qwen/Qwen2.5-7B-Instruct] [--group 8] [--groups-per-iter 2] [--iters 400]
        [--eval-every 10] [--patience 3] [--max-hours 20] [--name grpo]

One iteration: pick start states, and for each play `--group` episodes from identical bytes
(one emulator per member). Every decision is the direct player's request (same prompt builder,
same parser), sampled at `--temperature`. An episode ends when the state's goal is met
(`Goal.is_met` on `get_progress()`) or after its horizon (`--horizon-factor` times the k the
state was cut at, capped by the level's `max_steps`). Its return is the sum of
`evaluation/reward.ProgressReward` over its steps. Advantages are group-normalised returns;
a group whose returns are all equal carries no signal and is skipped. The loss is the
policy gradient on the sampled reply tokens (on-policy, one update per batch, so no ratio
or clipping; no KL term), averaged over at most `--decisions-per-episode` decisions drawn
from each episode.

Every `--eval-every` iterations each start state is played once greedily (temperature 0;
the emulator is deterministic, so one episode is exact). Training stops when the mean greedy
return has not risen for `--patience` evaluations in a row, or at `--max-hours`.

Writes runs/rl40/grpo/<name>/: config.json, metrics.jsonl (one line per iteration),
evals.jsonl, episodes.jsonl, and adapters (best/, last/, eval-<iter>/).

The model never sees anything the direct player would not: no history, no thinking trace.
Training code lives here, outside agents/; the player is unchanged.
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
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from agents.common import parse_action, render_observation
from agents.direct.player import build_prompt
from agents.direct.prompts import SYSTEM
from environments.protocol import Press
from evaluation.goals import Chain, Goal, goal_from_dict
from evaluation.reward import ProgressReward
from experiments.run import make_environment
from training.sft import LORA_TARGETS, device


@dataclass(frozen=True)
class Start:
    state: Path
    goal: Goal
    k: int  # steps Claude needed from here to the milestone (the largest, if one state serves several)
    horizon: int


@dataclass
class Episode:
    start: Start
    decisions: list[tuple[list[int], list[int]]] = field(default_factory=list)  # (prompt ids, reply ids)
    actions: list[str] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    invalid: int = 0
    met: bool = False

    @property
    def ret(self) -> float:
        return sum(self.rewards)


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


class Policy:
    """The LoRA model: samples replies for a batch of prompts and scores replies for the update."""

    def __init__(self, args: argparse.Namespace, dev: torch.device) -> None:
        self.dev = dev
        self.dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(args.model)
        self.tokenizer.pad_token = self.tokenizer.pad_token or self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=self.dtype).to(dev)
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
        if args.init_adapter:
            self.model = PeftModel.from_pretrained(base, args.init_adapter, is_trainable=True)
        else:
            self.model = get_peft_model(base, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
        self.end_ids = self.tokenizer("<|im_end|>", add_special_tokens=False)["input_ids"]

    def prompt_ids(self, user: str) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def sample(self, prompts: list[list[int]], temperature: float, max_new_tokens: int) -> list[list[int]]:
        self.model.eval()
        width = max(map(len, prompts))
        pad = self.tokenizer.pad_token_id
        ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device=self.dev)
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=self.dev)
        with torch.autocast(self.dev.type, dtype=self.dtype, enabled=self.dev.type == "cuda"):
            out = self.model.generate(
                input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, use_cache=True,
                do_sample=temperature > 0, temperature=temperature if temperature > 0 else None, top_p=1.0, top_k=0,
                pad_token_id=pad,
            )
        self.model.train()
        replies = []
        for row in out[:, width:].tolist():
            reply = []
            for token in row:  # keep up to and including the end-of-turn token
                reply.append(token)
                if token in (self.tokenizer.eos_token_id, *self.end_ids):
                    break
            while reply and reply[-1] == pad and pad not in self.end_ids:
                reply.pop()
            replies.append(reply)
        return replies

    def text(self, reply: list[int]) -> str:
        return self.tokenizer.decode(reply, skip_special_tokens=True)

    def mean_logprob(self, items: list[tuple[list[int], list[int]]]) -> torch.Tensor:
        """Mean log-probability of each reply given its prompt, one value per item (with grad)."""
        width = max(len(p) + len(r) for p, r in items)
        pad = self.tokenizer.pad_token_id
        ids = torch.full((len(items), width), pad, device=self.dev)
        mask = torch.zeros((len(items), width), dtype=torch.long, device=self.dev)
        target = torch.zeros((len(items), width), dtype=torch.bool, device=self.dev)
        for row, (p, r) in enumerate(items):
            seq = p + r
            ids[row, : len(seq)] = torch.tensor(seq, device=self.dev)
            mask[row, : len(seq)] = 1
            target[row, len(p): len(seq)] = True
        with torch.autocast(self.dev.type, dtype=self.dtype, enabled=self.dev.type == "cuda"):
            logits = self.model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        logp = torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
        chosen = target[:, 1:]
        return (logp * chosen).sum(-1) / chosen.sum(-1).clamp(min=1)


def play(policy: Policy, envs: list, start: Start, temperature: float, max_new_tokens: int) -> list[Episode]:
    """One episode per env, all from `start`'s bytes, stepped in lockstep with batched sampling."""
    episodes = [Episode(start) for _ in envs]
    reward = ProgressReward(start.goal)
    for env in envs:
        env.config = replace(env.config, initial_state=start.state)
        env.reset()
    legal = list(envs[0].legal_actions())
    live = list(range(len(envs)))
    for _ in range(start.horizon):
        if not live:
            break
        prompts = []
        for i in live:
            snapshot, _ = render_observation(envs[i].observe())
            prompts.append(policy.prompt_ids(build_prompt(start.goal.text, snapshot, legal)))
        replies = policy.sample(prompts, temperature, max_new_tokens)
        still = []
        for i, prompt, reply in zip(live, prompts, replies):
            episode, env = episodes[i], envs[i]
            action = parse_action(policy.text(reply), legal, require_label=False)
            episode.decisions.append((prompt, reply))
            before = dict(env.get_progress())
            if action is None:
                episode.invalid += 1  # no press, like an invalid decision in the runner; it still uses a step of the horizon
                episode.actions.append("<invalid>")
                after = before
            else:
                env.step(action)
                episode.actions.append(action.key)
                after = dict(env.get_progress())
            outcome = reward(before, after)
            episode.rewards.append(outcome.total)
            if outcome.goal_met:
                episode.met = True
            else:
                still.append(i)
        live = still
    return episodes


def update(policy: Policy, optimizer, groups: list[list[Episode]], per_episode: int, micro: int, rng: random.Random) -> dict[str, float]:
    items: list[tuple[list[int], list[int], float]] = []
    used = 0
    for group in groups:
        returns = torch.tensor([e.ret for e in group])
        if returns.std() == 0:
            continue
        used += 1
        advantages = (returns - returns.mean()) / (returns.std() + 1e-4)
        for episode, advantage in zip(group, advantages.tolist()):
            chosen = rng.sample(episode.decisions, min(per_episode, len(episode.decisions)))
            items += [(p, r, advantage) for p, r in chosen]
    if not items:
        return {"groups_with_signal": 0, "loss": 0.0, "samples": 0}
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for start in range(0, len(items), micro):
        chunk = items[start:start + micro]
        logp = policy.mean_logprob([(p, r) for p, r, _ in chunk])
        adv = torch.tensor([a for _, _, a in chunk], device=logp.device)
        loss = -(adv * logp).sum() / len(items)
        loss.backward()
        total += loss.item()
    torch.nn.utils.clip_grad_norm_([q for q in policy.model.parameters() if q.requires_grad], 1.0)
    optimizer.step()
    return {"groups_with_signal": used, "loss": total, "samples": len(items)}


def evaluate(policy: Policy, env, starts: list[Start], max_new_tokens: int) -> dict[str, Any]:
    results = []
    for start in starts:
        (episode,) = play(policy, [env], start, 0.0, max_new_tokens)
        results.append({"state": str(start.state), "task_id": start.goal.task_id, "k": start.k, "return": episode.ret,
                        "met": episode.met, "steps": len(episode.actions), "invalid": episode.invalid})
    return {"mean_return": sum(r["return"] for r in results) / len(results),
            "success": sum(r["met"] for r in results) / len(results), "results": results}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="run config: its environment and chain (for level budgets)")
    p.add_argument("--starts", type=Path, default=Path("runs/rl40/data/start_states.json"))
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--init-adapter", type=Path, help="SFT adapter to start from")
    p.add_argument("--rank", type=int, default=16, help="LoRA rank when starting without an adapter")
    p.add_argument("--name", default="grpo")
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--groups-per-iter", type=int, default=2)
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=6)
    p.add_argument("--horizon-factor", type=float, default=2.0)
    p.add_argument("--min-horizon", type=int, default=30)
    p.add_argument("--decisions-per-episode", type=int, default=48)
    p.add_argument("--micro", type=int, default=8, help="decisions per forward/backward pass")
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--max-hours", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("runs/rl40/grpo"))
    args = p.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    spec = json.loads(args.config.read_text())
    chain = goal_from_dict(spec["goal"])
    if not isinstance(chain, Chain):
        raise SystemExit("--config must hold a chain goal")
    starts = load_starts(args.starts, chain, args.horizon_factor, args.min_horizon)
    run_dir = args.out / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = device()
    policy = Policy(args, dev)
    optimizer = torch.optim.AdamW([q for q in policy.model.parameters() if q.requires_grad], lr=args.lr, weight_decay=0.0)
    envs = [make_environment(spec["environment"]) for _ in range(args.group)]
    config = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "device": dev.type,
              "environment": spec["environment"], "reward": "evaluation.reward.ProgressReward(per_key=1, completion=1, step_cost=0)",
              "starts": [{"state": str(s.state), "task_id": s.goal.task_id, "k": s.k, "horizon": s.horizon} for s in starts]}
    (run_dir / "config.json").write_text(json.dumps(config, indent=1))

    started = time.time()
    best, flat, history = -math.inf, 0, []

    def checkpoint(iteration: int) -> bool:
        """Evaluate, save, and say whether to stop."""
        nonlocal best, flat
        result = evaluate(policy, envs[0], starts, args.max_new_tokens)
        result.update(iter=iteration, elapsed_h=(time.time() - started) / 3600)
        with (run_dir / "evals.jsonl").open("a") as log:
            log.write(json.dumps(result) + "\n")
        policy.model.save_pretrained(run_dir / f"eval-{iteration:04d}")
        print(f"eval iter {iteration}: mean return {result['mean_return']:.3f}, success {result['success']:.2f}")
        if result["mean_return"] > best:
            best, flat = result["mean_return"], 0
            policy.model.save_pretrained(run_dir / "best")
        else:
            flat += 1
        return flat >= args.patience

    stop = checkpoint(0)
    with (run_dir / "metrics.jsonl").open("a") as metrics, (run_dir / "episodes.jsonl").open("a") as episodes_log:
        for iteration in tqdm(range(1, args.iters + 1), desc="grpo"):
            if stop or time.time() - started > args.max_hours * 3600:
                break
            groups = []
            for start in rng.sample(starts, min(args.groups_per_iter, len(starts))):
                group = play(policy, envs, start, args.temperature, args.max_new_tokens)
                groups.append(group)
                for e in group:
                    episodes_log.write(json.dumps({"iter": iteration, "state": str(start.state), "task_id": start.goal.task_id,
                                                   "return": e.ret, "met": e.met, "steps": len(e.actions), "invalid": e.invalid,
                                                   "actions": "".join(a[0] if a != "<invalid>" else "?" for a in e.actions)}) + "\n")
            stats = update(policy, optimizer, groups, args.decisions_per_episode, args.micro, rng)
            all_eps = [e for g in groups for e in g]
            row = {"iter": iteration, "elapsed_h": (time.time() - started) / 3600,
                   "mean_return": sum(e.ret for e in all_eps) / len(all_eps),
                   "success": sum(e.met for e in all_eps) / len(all_eps),
                   "invalid_rate": sum(e.invalid for e in all_eps) / max(1, sum(len(e.actions) for e in all_eps)), **stats}
            metrics.write(json.dumps(row) + "\n")
            metrics.flush()
            episodes_log.flush()
            if iteration % args.eval_every == 0:
                stop = checkpoint(iteration)
    policy.model.save_pretrained(run_dir / "last")
    print(f"done after {(time.time() - started) / 3600:.2f} h; best mean greedy return {best:.3f}")


if __name__ == "__main__":
    main()
