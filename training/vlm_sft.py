"""Supervised fine-tuning of a language-model LoRA on VLM frame->action records (#97, #99).

    python -m training.vlm_sft --data runs/vlm/data --model Qwen/Qwen3-VL-8B-Instruct --name vlm-sft-r16
        [--frame-scale 4] [--epochs 2] [--rank 16] [--alpha 32] [--lr 1e-4]
        [--cap battle:A=1500] [--max-steps N] [--eval-limit N]
    python -m training.vlm_sft --data runs/vlm/data --model Qwen/Qwen3-VL-8B-Instruct --name vlm-sft-reeval
        --adapter runs/rl40/vlm_sft/vlm-sft-r16/adapter

Reads `vlm_train.jsonl` and `vlm_heldout.jsonl` written by `training.vlm_data`. Applies
`frame_scale` (default 4: 240x160 -> 960x640) at load time with nearest-neighbor scaling,
freezes the vision encoder, and trains a LoRA (r=16, alpha=32) on the language-model projections
only. Loss is computed on the assistant reply tokens only (same masking invariant as
`training.sft`). Caps (`battle:A=1500` default) and level upsampling are reused verbatim from
`training.sft` so text and VLM runs differ only in input modality.

Writes runs/rl40/vlm_sft/<name>/ (gitignored): config.json, metrics.jsonl (including per-step
wall time and peak CUDA VRAM), adapter/ (loadable in vLLM with `--enable-lora --max-lora-rank 16
--lora-modules porygon-vlm-sft=<path>`), and eval.json with every held-out greedy prediction,
overall accuracy + 95% Wilson CI, overworld / battle / dialogue splits, and comparison against
the always-UP baseline (0.323 on no-op-free held-out records).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

from training.sft import (
    DEFAULT_UPSAMPLE,
    LORA_TARGETS,
    apply_caps,
    apply_upsampling,
    device,
    load_records,
    parse_caps,
    parse_upsample,
)
from training.vlm_data import parse_answer

DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
DEFAULT_FRAME_SCALE = 4
ALWAYS_UP_REFERENCE = 0.323
EVAL_SPLITS = ("overworld", "battle", "dialogue")
_WILSON_Z_95 = 1.959963984540054


def wilson_ci(hits: int, total: int, z: float = _WILSON_Z_95) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = hits / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return (max(0.0, center - margin), min(1.0, center + margin))


def frame_of(record: Mapping[str, Any]) -> str:
    """Return the image path stored in a VLM chat record's user turn."""
    for item in record["messages"][1]["content"]:
        if isinstance(item, Mapping) and item.get("type") == "image":
            return str(item["image"])
    raise ValueError("VLM record is missing an image entry in messages[1].content")


def resolve_frame_path(frame: str | Path, frames_root: Path | None = None) -> Path:
    """Resolve a frame path directly or under frames_root."""
    path = Path(frame)
    if path.is_file():
        return path
    if frames_root is not None:
        for candidate in (frames_root / path, frames_root / path.name, frames_root.parent / path):
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"frame not found: {frame}")


def load_frame(path: Path, scale: int = DEFAULT_FRAME_SCALE) -> Image.Image:
    """Load an RGB frame and upscale by integer factor `scale` using nearest-neighbor."""
    if scale < 1:
        raise ValueError(f"frame_scale must be >= 1, got {scale}")
    with Image.open(path) as img:
        rgb = img.convert("RGB")
    if scale == 1:
        return rgb
    return rgb.resize((rgb.width * scale, rgb.height * scale), Image.Resampling.NEAREST)


def freeze_vision_encoder(model: torch.nn.Module) -> int:
    """Freeze all vision-encoder parameters and return the count of frozen parameter tensors."""
    frozen = 0
    for name, param in model.named_parameters():
        if "visual" in name or "vision" in name:
            param.requires_grad = False
            frozen += 1
    return frozen


def apply_lm_lora(model: torch.nn.Module, *, rank: int = 16, alpha: int = 32, dropout: float = 0.05) -> PeftModel:
    """Freeze vision encoder and wrap language-model projections in a vLLM-compatible LoRA."""
    freeze_vision_encoder(model)
    lora_config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=list(LORA_TARGETS),
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_config)
    vision_trainable = [
        name for name, param in peft_model.named_parameters()
        if param.requires_grad and ("visual" in name or "vision" in name)
    ]
    if vision_trainable:
        raise ValueError(f"vision encoder parameters must stay frozen, got trainable: {vision_trainable[:5]}")
    return peft_model


def format_chat_texts(processor: Any, record: Mapping[str, Any]) -> tuple[str, str, str]:
    """Return (prompt_text, reply_text, clean_full_text) with trailing reply newline stripped."""
    prompt = processor.apply_chat_template(record["messages"][:-1], tokenize=False, add_generation_prompt=True)
    full = processor.apply_chat_template(record["messages"], tokenize=False)
    if not full.startswith(prompt):
        raise ValueError("chat template does not extend the prompt with the reply")
    reply = full[len(prompt):].rstrip("\n")
    if not reply:
        raise ValueError("assistant reply is empty after chat template formatting")
    return prompt, reply, prompt + reply


def build_reply_labels(
    processor: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_texts: Sequence[str],
    reply_texts: Sequence[str],
    images: Sequence[Image.Image],
) -> torch.Tensor:
    """Mask every prompt and padding token with -100, leaving loss on assistant reply tokens only."""
    tokenizer = processor.tokenizer
    labels = torch.full_like(input_ids, -100)
    for row, (prompt_text, reply_text, image) in enumerate(zip(prompt_texts, reply_texts, images)):
        active = attention_mask[row].nonzero(as_tuple=False).squeeze(-1)
        seq_ids = input_ids[row, active].tolist()
        reply_ids = tokenizer(reply_text, add_special_tokens=False)["input_ids"]
        if not reply_ids:
            raise ValueError("tokenized assistant reply is empty")
        if len(reply_ids) < len(seq_ids) and seq_ids[-len(reply_ids):] == reply_ids:
            reply_positions = active[-len(reply_ids):]
        else:
            prompt_only = processor(text=[prompt_text], images=[image], padding=False, return_tensors="pt")
            prompt_ids = prompt_only["input_ids"][0].tolist()
            prompt_len = len(prompt_ids)
            if prompt_len >= len(seq_ids) or seq_ids[:prompt_len] != prompt_ids:
                raise ValueError("prompt tokens do not form a strict prefix of the full sequence")
            reply_positions = active[prompt_len:]
        labels[row, reply_positions] = input_ids[row, reply_positions]
    return labels


def collate_vlm(
    processor: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    frame_scale: int = DEFAULT_FRAME_SCALE,
    frames_root: Path | None = None,
    dev: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Load/scale frames, process multimodal chat records, and attach reply-only labels."""
    processor.tokenizer.padding_side = "right"
    prompt_texts: list[str] = []
    reply_texts: list[str] = []
    full_texts: list[str] = []
    images: list[Image.Image] = []
    for record in records:
        prompt, reply, clean_full = format_chat_texts(processor, record)
        prompt_texts.append(prompt)
        reply_texts.append(reply)
        full_texts.append(clean_full)
        images.append(load_frame(resolve_frame_path(frame_of(record), frames_root), scale=frame_scale))

    batch = processor(text=full_texts, images=images, padding=True, return_tensors="pt")
    labels = build_reply_labels(
        processor, batch["input_ids"], batch["attention_mask"], prompt_texts, reply_texts, images,
    )
    out = {k: (v.to(dev) if dev is not None and isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    out["labels"] = labels.to(dev) if dev is not None else labels
    return out


def summarize_eval(
    predictions: Sequence[Mapping[str, Any]],
    *,
    train_records: Sequence[Mapping[str, Any]] | None = None,
    always_up_reference: float = ALWAYS_UP_REFERENCE,
) -> dict[str, Any]:
    """Aggregate held-out predictions into accuracy, 95% Wilson CIs, context splits, and baselines."""
    hits: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    predicted_counts: Counter[str] = Counter()
    expected_counts: Counter[str] = Counter()
    invalid_count = 0

    for row in predictions:
        expected = row["expected"]
        guess = row["predicted"]
        ctx = row.get("context")
        correct = bool(row.get("correct", guess == expected))
        expected_counts[expected] += 1
        predicted_counts[guess] += 1
        if guess == "<invalid>":
            invalid_count += 1
        totals["all"] += 1
        hits["all"] += int(correct)
        if ctx is not None:
            totals[ctx] += 1
            hits[ctx] += int(correct)

    total = totals["all"]
    overall_acc = hits["all"] / total if total else 0.0
    overall_ci = list(wilson_ci(hits["all"], total)) if total else [0.0, 0.0]

    extra_contexts = sorted(k for k in totals if k != "all" and k not in EVAL_SPLITS)
    split_names = list(EVAL_SPLITS) + extra_contexts
    accuracy: dict[str, float | None] = {"all": overall_acc}
    counts: dict[str, int] = {"all": total}
    ci_map: dict[str, list[float] | None] = {"all": overall_ci}
    splits: dict[str, dict[str, Any]] = {}
    for name in split_names:
        n = totals.get(name, 0)
        h = hits.get(name, 0)
        acc = (h / n) if n else None
        ci = list(wilson_ci(h, n)) if n else None
        counts[name] = n
        accuracy[name] = acc
        ci_map[name] = ci
        splits[name] = {"count": n, "hits": h, "accuracy": acc, "wilson_ci_95": ci}

    always_up_heldout = expected_counts["UP"] / total if total else 0.0
    majority_held_action, majority_held_count = (
        expected_counts.most_common(1)[0] if expected_counts else (None, 0)
    )
    summary: dict[str, Any] = {
        "overall_accuracy": overall_acc,
        "overall_wilson_ci_95": overall_ci,
        "accuracy": accuracy,
        "wilson_ci_95": ci_map,
        "count": counts,
        "splits": splits,
        "always_up_reference_accuracy": always_up_reference,
        "always_up_heldout_accuracy": always_up_heldout,
        "delta_vs_always_up_reference": overall_acc - always_up_reference,
        "beats_always_up_reference": overall_acc > always_up_reference,
        "ci_lower_beats_always_up_reference": overall_ci[0] > always_up_reference,
        "majority_heldout_action": majority_held_action,
        "majority_heldout_accuracy": (majority_held_count / total) if total else 0.0,
        "invalid_count": invalid_count,
        "invalid_rate": (invalid_count / total) if total else 0.0,
        "predicted": dict(predicted_counts.most_common()),
        "predictions": [dict(row) for row in predictions],
    }
    if train_records:
        train_actions = Counter(r.get("action") or r["messages"][-1]["content"] for r in train_records)
        majority_train = train_actions.most_common(1)[0][0]
        summary["majority_train_action"] = majority_train
        summary["majority_train_accuracy"] = (expected_counts[majority_train] / total) if total else 0.0
    return summary


@torch.no_grad()
def evaluate_vlm(
    model: torch.nn.Module,
    processor: Any,
    records: Sequence[Mapping[str, Any]],
    dev: torch.device,
    *,
    batch_size: int = 4,
    frame_scale: int = DEFAULT_FRAME_SCALE,
    frames_root: Path | None = None,
    max_new_tokens: int | None = None,
    train_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Greedy generation on held-out VLM records, parsed via `training.vlm_data.parse_answer`."""
    model.eval()
    prev_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
    if hasattr(model, "config"):
        model.config.use_cache = True
    processor.tokenizer.padding_side = "left"
    if max_new_tokens is None:
        max_new_tokens = 256 if any(r.get("teacher") for r in records) else 16

    rows: list[dict[str, Any]] = []
    for start in tqdm(range(0, len(records), batch_size), desc="eval"):
        chunk = records[start:start + batch_size]
        prompts = [
            processor.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True)
            for r in chunk
        ]
        images = [load_frame(resolve_frame_path(frame_of(r), frames_root), scale=frame_scale) for r in chunk]
        raw_inputs = processor(text=prompts, images=images, padding=True, return_tensors="pt")
        inputs = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in raw_inputs.items()}
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
        prompt_width = inputs["input_ids"].shape[1]
        for record, seq in zip(chunk, out[:, prompt_width:]):
            text = processor.tokenizer.decode(seq, skip_special_tokens=True)
            action = parse_answer(text, record["legal_actions"])
            guess = action if action is not None else "<invalid>"
            expected = record["action"]
            rows.append({
                "step": record["step"],
                "context": record.get("context"),
                "task_id": record.get("task_id"),
                "expected": expected,
                "predicted": guess,
                "correct": guess == expected,
                "raw_output": text,
            })

    processor.tokenizer.padding_side = "right"
    if prev_use_cache is not None and hasattr(model, "config"):
        model.config.use_cache = prev_use_cache
    model.train()
    return summarize_eval(rows, train_records=train_records)


def peak_vram_mib(dev: torch.device) -> float | None:
    if dev.type == "cuda":
        return round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 1)
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("runs/vlm/data"))
    p.add_argument("--frames-root", type=Path, default=None, help="optional root directory for relative frame paths")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--name", default="vlm-sft-r16")
    p.add_argument("--frame-scale", type=int, default=DEFAULT_FRAME_SCALE, help="integer upscale factor (4: 240x160 -> 960x640)")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=1, help="micro-batch size")
    p.add_argument("--accum", type=int, default=32, help="gradient accumulation steps")
    p.add_argument("--cap", action="append", default=None, metavar="CONTEXT:ACTION=N")
    p.add_argument("--upsample", action="append", default=None, metavar="TASK_ID=N",
                   help="repeat that level's records N times; default " + " ".join(DEFAULT_UPSAMPLE))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, help="stop after this many optimizer steps (pilot / smoke tests)")
    p.add_argument("--eval-limit", type=int, help="evaluate on at most this many held-out records")
    p.add_argument("--eval-batch", type=int, default=4)
    p.add_argument("--eval-max-new-tokens", type=int, default=None)
    p.add_argument("--out", type=Path, default=Path("runs/rl40/vlm_sft"))
    p.add_argument("--adapter", type=Path, help="skip training: evaluate this saved adapter on the held-out set")
    args = p.parse_args()

    caps = parse_caps(args.cap if args.cap is not None else ["battle:A=1500"])
    upsample = parse_upsample(args.upsample if args.upsample is not None else DEFAULT_UPSAMPLE)
    frames_root = args.frames_root if args.frames_root is not None else args.data

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    run_dir = args.out / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = device()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

    train = apply_upsampling(apply_caps(load_records(args.data / "vlm_train.jsonl"), caps, args.seed), upsample)
    heldout = load_records(args.data / "vlm_heldout.jsonl")
    if args.eval_limit:
        heldout = random.Random(args.seed).sample(heldout, min(args.eval_limit, len(heldout)))

    processor = AutoProcessor.from_pretrained(args.model)
    tokenizer = processor.tokenizer
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    train_steps_done = 0
    if args.adapter:
        base = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=dtype).to(dev)
        model = PeftModel.from_pretrained(base, args.adapter)
        config = {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "heldout_records": len(heldout),
            "device": dev.type,
        }
        (run_dir / "config.json").write_text(json.dumps(config, indent=1))
        started = time.time()
    else:
        base = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=dtype).to(dev)
        if hasattr(base, "config"):
            base.config.use_cache = False
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        model = apply_lm_lora(base, rank=args.rank, alpha=args.alpha)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.0)
        per_epoch = math.ceil(len(train) / args.batch / args.accum)
        total = args.max_steps or math.ceil(per_epoch * args.epochs)
        scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, total // 20), total)

        config = {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "caps": {f"{c}:{a}": n for (c, a), n in caps.items()},
            "upsample_factors": upsample,
            "train_records": len(train),
            "heldout_records": len(heldout),
            "optimizer_steps": total,
            "trainable_parameters": sum(p.numel() for p in trainable_params),
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "device": dev.type,
            "train_actions": dict(Counter(r["action"] for r in train).most_common()),
        }
        (run_dir / "config.json").write_text(json.dumps(config, indent=1))
        print(json.dumps(config, indent=1))

        started = time.time()
        step_started = started
        step, micro = 0, 0
        accum_loss = 0.0
        model.train()
        with (run_dir / "metrics.jsonl").open("a") as log, tqdm(total=total, desc="vlm-sft") as bar:
            while step < total:
                order = list(range(len(train)))
                rng.shuffle(order)
                for offset in range(0, len(order), args.batch):
                    chunk = [train[i] for i in order[offset:offset + args.batch]]
                    batch = collate_vlm(processor, chunk, frame_scale=args.frame_scale, frames_root=frames_root, dev=dev)
                    with torch.autocast(dev.type, dtype=dtype, enabled=dev.type == "cuda"):
                        loss = model(**batch).loss / args.accum
                    loss.backward()
                    accum_loss += loss.item()
                    micro += 1
                    if micro % args.accum:
                        continue
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    now = time.time()
                    elapsed = now - started
                    step_s = now - step_started
                    step_started = now
                    bar.update(1)
                    record = {
                        "step": step,
                        "loss": accum_loss,
                        "lr": scheduler.get_last_lr()[0],
                        "step_s": round(step_s, 3),
                        "sec_per_step": round(elapsed / step, 3),
                        "elapsed_s": round(elapsed, 3),
                        "peak_vram_mib": peak_vram_mib(dev),
                    }
                    accum_loss = 0.0
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    if not math.isfinite(record["loss"]):
                        raise SystemExit(f"non-finite loss at step {step}")
                    if step >= total:
                        break
        train_steps_done = step
        adapter_dir = run_dir / "adapter"
        model.save_pretrained(adapter_dir)
        processor.save_pretrained(adapter_dir)

    train_seconds = time.time() - started
    result = evaluate_vlm(
        model,
        processor,
        heldout,
        dev,
        batch_size=args.eval_batch,
        frame_scale=args.frame_scale,
        frames_root=frames_root,
        max_new_tokens=args.eval_max_new_tokens,
        train_records=train,
    )
    result.update({
        "model": args.model,
        "frame_scale": args.frame_scale,
        "train_seconds": round(train_seconds, 3),
        "mean_sec_per_step": round(train_seconds / train_steps_done, 3) if train_steps_done else None,
        "peak_vram_mib": peak_vram_mib(dev),
    })
    (run_dir / "eval.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "predictions"}, indent=1))


if __name__ == "__main__":
    main()
