"""Score an MLX model (optionally with a LoRA adapter) on SFT records: reply log-probs and action accuracy.

    python -m training.mlx_eval logprobs runs/rl40/mlx_data/valid.jsonl [--adapter PATH] [--limit 50]
    python -m training.mlx_eval accuracy runs/rl40/data/sft_heldout.jsonl [--adapter PATH] [--limit N] [--out FILE]

`logprobs` tokenizes each record exactly as mlx_lm.lora's ChatDataset does with mask_prompt
(the full chat, and the chat without the reply plus the generation prompt, as the offset),
and reports every reply token's log-probability. Its mean is the validation loss mlx_lm prints.
`accuracy` generates greedily (at most 6 tokens), parses the reply as the direct player does,
and reports accuracy overall, per context and per level, next to the majority-class baselines.
Run with the mlx venv's python, from the repo root.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load

from agents.common import parse_action
from environments.protocol import Press


def legal_of(record: dict) -> list[Press]:
    line = next(l for l in record["messages"][1]["content"].splitlines() if l.startswith("Legal actions: "))
    return [Press(k) for k in line.removeprefix("Legal actions: ").split(", ")]


def reply_logprobs(model, tokenizer, messages: list[dict]) -> list[tuple[str, float]]:
    full = tokenizer.apply_chat_template(messages, return_dict=False)
    offset = len(tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, return_dict=False))
    logits = model(mx.array(full)[None])[0]
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return [(tokenizer.decode([full[i]]), logp[i - 1, full[i]].item()) for i in range(offset, len(full))]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["logprobs", "accuracy"])
    p.add_argument("records", type=Path)
    p.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    records = [json.loads(line) for line in args.records.open()]
    if args.limit:
        records = records[: args.limit]
    model, tokenizer = load(args.model, adapter_path=str(args.adapter) if args.adapter else None)

    if args.mode == "logprobs":
        by_action: dict[str, list[float]] = defaultdict(list)
        all_tokens: list[float] = []
        first_token: dict[str, list[float]] = defaultdict(list)
        for i, record in enumerate(records):
            scored = reply_logprobs(model, tokenizer, record["messages"])
            action = record["messages"][-1]["content"]
            if i < 5:
                print(action, [(t, round(v, 3)) for t, v in scored])
            all_tokens += [v for _, v in scored]
            by_action[action] += [v for _, v in scored]
            first_token[action].append(scored[0][1])
        result = {
            "records": len(records),
            "mean_token_nll": -sum(all_tokens) / len(all_tokens),
            "tokens_per_reply": len(all_tokens) / len(records),
            "mean_token_nll_by_action": {a: -sum(v) / len(v) for a, v in by_action.items()},
            "first_token_nll_by_action": {a: -sum(v) / len(v) for a, v in first_token.items()},
            "count_by_action": {a: len(v) for a, v in first_token.items()},
        }
    else:
        hits, totals, predicted = Counter(), Counter(), Counter()
        for record in records:
            prompt = tokenizer.apply_chat_template(record["messages"][:-1], add_generation_prompt=True, tokenize=False)
            text = generate(model, tokenizer, prompt=prompt, max_tokens=6, verbose=False)
            action = parse_action(text, legal_of(record), require_label=False)
            guess = action.key if action else "<invalid>"
            predicted[guess] += 1
            truth = record["messages"][-1]["content"]
            keys = ["all", f"context:{record.get('context')}", f"task:{record.get('task_id')}", f"action:{truth}"]
            if truth != "WAIT":
                keys.append("not_WAIT")
            for key in keys:
                totals[key] += 1
                hits[key] += guess == truth
        truths = Counter(r["messages"][-1]["content"] for r in records)
        per_action = {k.removeprefix("action:"): hits[k] / totals[k] for k in totals if k.startswith("action:")}
        result = {
            "records": len(records),
            "accuracy": {k: hits[k] / totals[k] for k in totals},
            "per_action_accuracy": per_action,  # recall per true action, so "always WAIT" scores 0 everywhere else
            "macro_accuracy_excluding_WAIT": sum(v for a, v in per_action.items() if a != "WAIT") / max(1, sum(a != "WAIT" for a in per_action)),
            "count": dict(totals),
            "predicted": dict(predicted.most_common()),
            "majority_heldout_action": truths.most_common(1)[0][0],
            "majority_heldout_accuracy": truths.most_common(1)[0][1] / len(records),
            "train_majority_A_accuracy": truths["A"] / len(records),
        }
    result.update(model=args.model, adapter=str(args.adapter) if args.adapter else None, file=str(args.records))
    print(json.dumps(result, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
