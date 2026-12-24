"""Supervised fine-tuning of a LoRA on expert decisions, in the direct player's prompt format.

    python -m training.sft --data runs/rl40/data --model Qwen/Qwen2.5-7B-Instruct --name sft-r16
        [--epochs 2] [--rank 16] [--lr 1e-4] [--cap battle:A=1500] [--max-steps N] [--eval-limit N]
    python -m training.sft --data runs/rl40/data --model Qwen/Qwen2.5-7B-Instruct --name sft-r16-reeval --adapter runs/rl40/sft/sft-r16/adapter

Reads `sft_train.jsonl` and `sft_heldout.jsonl` written by `training.data`. Loss is on the
assistant reply only (the action name and the end-of-turn token). `--cap CONTEXT:ACTION=N`
keeps at most N training records of that kind, chosen with a fixed seed; the default thins
battle A presses, which are 71% of Claude's records, so overworld moves are not drowned out.

Writes runs/rl40/sft/<name>/ (gitignored): config.json, metrics.jsonl, adapter/ (serve it with
vLLM `--enable-lora --lora-modules porygon-sft=<path>`), and eval.json with held-out action
accuracy from greedy generation parsed exactly as the direct player parses it, per context,
next to the majority-class baselines, and every held-out prediction. `--adapter` skips training
and evaluates a saved adapter on the held-out set.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from agents.common import parse_action
from environments.protocol import Press

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open()]


def apply_caps(records: list[dict[str, Any]], caps: dict[tuple[str, str], int], seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        groups[(record["context"], record.get("action") or record["messages"][-1]["content"])].append(index)
    keep = set(range(len(records)))
    for key, cap in caps.items():
        members = groups.get(key, [])
        if len(members) > cap:
            keep -= set(members) - set(rng.sample(members, cap))
    return [records[i] for i in sorted(keep)]


def apply_upsampling(records: list[dict[str, Any]], factors: dict[str, int]) -> list[dict[str, Any]]:
    """Repeat each record of a listed task (level) `factor` times in all; others once."""
    return [r for r in records for _ in range(factors.get(r["task_id"], 1))]


def parse_upsample(items: list[str]) -> dict[str, int]:
    return {task: int(n) for task, _, n in (item.partition("=") for item in items)}


# Levels the chain v2 eval scores, which are a few percent of Claude's records.
DEFAULT_UPSAMPLE = ["firered-downstairs=8", "firered-leave-house=8", "firered-starter=3", "firered-reach-route-1=2"]


def encode(tokenizer, record: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Token ids of prompt + reply, and labels with the prompt masked out."""
    prompt = tokenizer.apply_chat_template(record["messages"][:-1], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(record["messages"], tokenize=False)
    if not full.startswith(prompt):
        raise ValueError("chat template does not extend the prompt with the reply")
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    reply_ids = tokenizer(full[len(prompt):].rstrip("\n"), add_special_tokens=False)["input_ids"]
    return prompt_ids + reply_ids, [-100] * len(prompt_ids) + reply_ids


def batches(encoded: list[tuple[list[int], list[int]]], size: int, rng: random.Random) -> list[list[int]]:
    """Index batches of similar length (less padding), in shuffled order."""
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]) + rng.random())
    chunks = [order[i:i + size] for i in range(0, len(order), size)]
    rng.shuffle(chunks)
    return chunks


def collate(encoded, indices, pad_id: int, dev: torch.device) -> dict[str, torch.Tensor]:
    width = max(len(encoded[i][0]) for i in indices)
    ids = torch.full((len(indices), width), pad_id)
    labels = torch.full((len(indices), width), -100)
    mask = torch.zeros((len(indices), width), dtype=torch.long)
    for row, i in enumerate(indices):
        tokens, target = encoded[i]
        ids[row, : len(tokens)] = torch.tensor(tokens)
        labels[row, : len(target)] = torch.tensor(target)
        mask[row, : len(tokens)] = 1
    return {"input_ids": ids.to(dev), "labels": labels.to(dev), "attention_mask": mask.to(dev)}


@torch.no_grad()
def action_accuracy(model, tokenizer, records: list[dict[str, Any]], dev: torch.device, batch_size: int) -> dict[str, Any]:
    """Greedy reply to each prompt, parsed like the direct player; accuracy overall and per context."""
    model.eval()
    tokenizer.padding_side = "left"
    hits: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    predicted: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    for start in tqdm(range(0, len(records), batch_size), desc="eval"):
        chunk = records[start:start + batch_size]
        prompts = [tokenizer.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True) for r in chunk]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        out = model.generate(**inputs, max_new_tokens=6, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        for record, row in zip(chunk, out[:, inputs["input_ids"].shape[1]:]):
            text = tokenizer.decode(row, skip_special_tokens=True)
            legal = [Press(key) for key in json_legal(record)]
            action = parse_action(text, legal, require_label=False)
            guess = action.key if action else "<invalid>"
            predicted[guess] += 1
            rows.append({"steps": record["steps"], "context": record["context"], "expected": record["messages"][-1]["content"], "predicted": guess})
            for key in ("all", record["context"]):
                totals[key] += 1
                hits[key] += guess == record["messages"][-1]["content"]
    tokenizer.padding_side = "right"
    model.train()
    return {
        "accuracy": {key: hits[key] / totals[key] for key in totals},
        "count": dict(totals),
        "predicted": dict(predicted.most_common()),
        "predictions": rows,
    }


def json_legal(record: dict[str, Any]) -> list[str]:
    """The legal action names, read back from the prompt's 'Legal actions:' line."""
    line = next(l for l in record["messages"][1]["content"].splitlines() if l.startswith("Legal actions: "))
    return line.removeprefix("Legal actions: ").split(", ")


def parse_caps(items: list[str]) -> dict[tuple[str, str], int]:
    caps = {}
    for item in items:
        kind, _, count = item.partition("=")
        context, _, action = kind.partition(":")
        caps[(context, action)] = int(count)
    return caps


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("runs/rl40/data"))
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--name", default="sft-r16")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=4, help="micro-batch")
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--cap", action="append", default=None, metavar="CONTEXT:ACTION=N")
    p.add_argument("--upsample", action="append", default=None, metavar="TASK_ID=N",
                   help="repeat that level's records N times; default " + " ".join(DEFAULT_UPSAMPLE))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, help="stop after this many optimizer steps (smoke tests)")
    p.add_argument("--eval-limit", type=int, help="evaluate on at most this many held-out records")
    p.add_argument("--eval-batch", type=int, default=16)
    p.add_argument("--out", type=Path, default=Path("runs/rl40/sft"))
    p.add_argument("--adapter", type=Path, help="skip training: evaluate this saved adapter on the held-out set")
    args = p.parse_args()
    caps = parse_caps(args.cap if args.cap is not None else ["battle:A=1500"])

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    run_dir = args.out / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = device()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

    upsample = parse_upsample(args.upsample if args.upsample is not None else DEFAULT_UPSAMPLE)
    train = apply_upsampling(apply_caps(load_records(args.data / "sft_train.jsonl"), caps, args.seed), upsample)
    heldout = load_records(args.data / "sft_heldout.jsonl")
    if args.eval_limit:
        heldout = random.Random(args.seed).sample(heldout, min(args.eval_limit, len(heldout)))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    if args.adapter:
        model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(dev), args.adapter)
        config = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "heldout_records": len(heldout), "device": dev.type}
        (run_dir / "config.json").write_text(json.dumps(config, indent=1))
        started = time.time()
    else:
        encoded = [encode(tokenizer, r) for r in tqdm(train, desc="tokenize")]
        tokens = sum(len(ids) for ids, _ in encoded)

        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(dev)
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
        optimizer = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr, weight_decay=0.0)
        per_epoch = math.ceil(len(encoded) / args.batch / args.accum)
        total = args.max_steps or math.ceil(per_epoch * args.epochs)
        scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, total // 20), total)

        config = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "caps": {f"{c}:{a}": n for (c, a), n in caps.items()}, "upsample_factors": upsample,
                  "train_records": len(train), "train_tokens": tokens, "heldout_records": len(heldout), "optimizer_steps": total, "device": dev.type,
                  "train_actions": dict(Counter(r["messages"][-1]["content"] for r in train).most_common())}
        (run_dir / "config.json").write_text(json.dumps(config, indent=1))
        print(json.dumps(config, indent=1))

        started = time.time()
        step, micro = 0, 0
        model.train()
        with (run_dir / "metrics.jsonl").open("a") as log, tqdm(total=total, desc="sft") as bar:
            while step < total:
                for indices in batches(encoded, args.batch, rng):
                    batch = collate(encoded, indices, tokenizer.pad_token_id, dev)
                    with torch.autocast(dev.type, dtype=dtype, enabled=dev.type == "cuda"):
                        loss = model(**batch).loss / args.accum
                    loss.backward()
                    micro += 1
                    if micro % args.accum:
                        continue
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    bar.update(1)
                    record = {"step": step, "loss": loss.item() * args.accum, "lr": scheduler.get_last_lr()[0], "elapsed_s": time.time() - started}
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    if not math.isfinite(record["loss"]):
                        raise SystemExit(f"non-finite loss at step {step}")
                    if step >= total:
                        break
        model.save_pretrained(run_dir / "adapter")
        tokenizer.save_pretrained(run_dir / "adapter")

    result = action_accuracy(model, tokenizer, heldout, dev, args.eval_batch)
    train_actions = Counter(r["messages"][-1]["content"] for r in train)
    held_actions = Counter(r["messages"][-1]["content"] for r in heldout)
    majority_train = train_actions.most_common(1)[0][0]
    majority_held = held_actions.most_common(1)[0][0]
    result.update({
        "train_seconds": time.time() - started,
        "majority_train_action": majority_train,
        "majority_train_accuracy": held_actions[majority_train] / len(heldout),
        "majority_heldout_action": majority_held,
        "majority_heldout_accuracy": held_actions[majority_held] / len(heldout),
    })
    (run_dir / "eval.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
