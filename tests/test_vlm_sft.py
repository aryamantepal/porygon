"""Unit tests for VLM LoRA SFT (#97, #99): loss masking, frame scaling, LoRA targeting, eval schema. CPU-only."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
for _module in ("PIL", "peft", "tqdm", "transformers"):  # the training stack, which the dev group leaves out
    pytest.importorskip(_module)

from PIL import Image

from training.sft import LORA_TARGETS, apply_caps, apply_upsampling
from training.vlm_sft import (
    ALWAYS_UP_REFERENCE,
    apply_lm_lora,
    build_reply_labels,
    collate_vlm,
    evaluate_vlm,
    format_chat_texts,
    load_frame,
    resolve_frame_path,
    summarize_eval,
    wilson_ci,
)


class FakeTokenizer:
    """Minimal deterministic whitespace/char tokenizer for CPU-only VLM masking tests."""

    pad_token_id = 0
    eos_token_id = 1
    padding_side = "right"

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1, "<|im_end|>": 2, "<|image_pad|>": 3}
        self._inv: dict[int, str] = {v: k for k, v in self._vocab.items()}

    def _encode_one(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in text.split(" "):
            if not piece:
                continue
            if piece not in self._vocab:
                idx = len(self._vocab)
                self._vocab[piece] = idx
                self._inv[idx] = piece
            ids.append(self._vocab[piece])
        return ids

    def __call__(self, text: str | list[str], *, add_special_tokens: bool = False) -> dict[str, Any]:
        if isinstance(text, str):
            return {"input_ids": self._encode_one(text)}
        return {"input_ids": [self._encode_one(t) for t in text]}

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        skip = {self.pad_token_id, self.eos_token_id, 2} if skip_special_tokens else set()
        return " ".join(self._inv.get(int(i), "") for i in ids if int(i) not in skip)


class FakeProcessor:
    """Minimal multimodal processor that expands `<image>` into image-patch tokens."""

    def __init__(self, image_tokens: int = 4) -> None:
        self.tokenizer = FakeTokenizer()
        self.image_tokens = image_tokens

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        assert not tokenize
        parts: list[str] = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if isinstance(content, list):
                body = " ".join("<image>" if item["type"] == "image" else item["text"] for item in content)
            else:
                body = str(content)
            parts.append(f"<|im_start|> {role} {body} <|im_end|>")
        if add_generation_prompt:
            parts.append("<|im_start|> assistant ")
            return " ".join(parts)
        return " ".join(parts) + "\n"

    def __call__(
        self,
        *,
        text: list[str],
        images: list[Image.Image],
        padding: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt" and len(text) == len(images)
        patch_str = " ".join(["<|image_pad|>"] * self.image_tokens)
        encoded = [self.tokenizer(t.replace("<image>", patch_str))["input_ids"] for t in text]
        width = max(len(seq) for seq in encoded) if padding else len(encoded[0])
        ids = torch.full((len(encoded), width), self.tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(encoded), width), dtype=torch.long)
        for row, seq in enumerate(encoded):
            if self.tokenizer.padding_side == "left":
                ids[row, width - len(seq):] = torch.tensor(seq, dtype=torch.long)
                mask[row, width - len(seq):] = 1
            else:
                ids[row, :len(seq)] = torch.tensor(seq, dtype=torch.long)
                mask[row, :len(seq)] = 1
        pixel_values = torch.stack([torch.tensor([img.width, img.height], dtype=torch.float32) for img in images])
        return {"input_ids": ids, "attention_mask": mask, "pixel_values": pixel_values}


def _make_record(frame: str, action: str = "UP", *, context: str = "overworld", task_id: str = "firered-downstairs",
                 step: int = 0, reply: str | None = None, teacher: bool = False) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": "Play the game."},
            {"role": "user", "content": [
                {"type": "image", "image": frame},
                {"type": "text", "text": "Goal: Walk downstairs. Legal actions: UP, DOWN, A"},
            ]},
            {"role": "assistant", "content": reply if reply is not None else f"<answer>{action}</answer>"},
        ],
        "step": step,
        "action": action,
        "legal_actions": ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "WAIT"],
        "task_id": task_id,
        "context": context,
        "teacher": teacher,
    }


def test_frame_scaling_upscales_240x160_to_960x640_with_nearest_neighbor(tmp_path: Path):
    frame = tmp_path / "frame.png"
    Image.new("RGB", (240, 160), color=(10, 20, 30)).save(frame)

    scaled = load_frame(frame, scale=4)
    assert scaled.size == (960, 640) and scaled.mode == "RGB"
    assert load_frame(frame, scale=1).size == (240, 160)

    # Verify exact nearest-neighbor block replication (no interpolation blur).
    tiny = tmp_path / "tiny.png"
    img = Image.new("RGB", (2, 2))
    img.putdata([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)])
    img.save(tiny)
    up = load_frame(tiny, scale=4)
    assert up.size == (8, 8)
    assert up.getpixel((0, 0)) == (255, 0, 0) and up.getpixel((3, 3)) == (255, 0, 0)
    assert up.getpixel((4, 0)) == (0, 255, 0) and up.getpixel((7, 3)) == (0, 255, 0)
    assert up.getpixel((0, 4)) == (0, 0, 255) and up.getpixel((4, 4)) == (255, 255, 0)

    with pytest.raises(ValueError):
        load_frame(frame, scale=0)


def test_resolve_frame_path_supports_direct_and_roots(tmp_path: Path):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    img_path = frames_dir / "000001.png"
    Image.new("RGB", (4, 4)).save(img_path)

    assert resolve_frame_path(img_path) == img_path
    assert resolve_frame_path("frames/000001.png", frames_root=tmp_path) == img_path
    assert resolve_frame_path("nested/000001.png", frames_root=frames_dir) == img_path
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    assert resolve_frame_path("frames/000001.png", frames_root=data_dir) == img_path

    with pytest.raises(FileNotFoundError):
        resolve_frame_path("missing/999999.png", frames_root=tmp_path)


def test_reply_only_loss_masking_masks_prompt_image_and_padding_tokens(tmp_path: Path):
    img_path = tmp_path / "000000.png"
    Image.new("RGB", (240, 160), color=(0, 0, 0)).save(img_path)
    processor = FakeProcessor(image_tokens=6)

    rec_short = _make_record(str(img_path), action="UP", step=0)
    rec_long = _make_record(
        str(img_path),
        action="A",
        step=1,
        reply="<perception> Menu visible. </perception> <reasoning> Press A. </reasoning> <answer>A</answer>",
        teacher=True,
    )

    batch = collate_vlm(processor, [rec_short, rec_long], frame_scale=4)
    assert batch["pixel_values"].tolist() == [[960.0, 640.0], [960.0, 640.0]]

    ids, mask, labels = batch["input_ids"], batch["attention_mask"], batch["labels"]
    for row, rec in enumerate([rec_short, rec_long]):
        prompt_text, reply_text, _ = format_chat_texts(processor, rec)
        prompt_ids = processor(text=[prompt_text], images=[Image.new("RGB", (4, 4))], padding=False)["input_ids"][0]
        reply_ids = processor.tokenizer(reply_text, add_special_tokens=False)["input_ids"]

        # Prompt tokens (including all 6 image pad tokens) are masked to -100.
        assert (labels[row, : len(prompt_ids)] == -100).all()
        # Reply tokens equal input_ids verbatim.
        reply_slice = labels[row, len(prompt_ids) : len(prompt_ids) + len(reply_ids)]
        assert reply_slice.tolist() == reply_ids
        assert reply_slice.tolist() == ids[row, len(prompt_ids) : len(prompt_ids) + len(reply_ids)].tolist()
        # Padding tokens are masked to -100.
        pad_positions = (mask[row] == 0).nonzero(as_tuple=False).squeeze(-1)
        if pad_positions.numel() > 0:
            assert (labels[row, pad_positions] == -100).all()


def test_reply_masking_fallback_prefix_path():
    processor = FakeProcessor(image_tokens=3)
    img = Image.new("RGB", (4, 4))
    prompt_text = "<|im_start|> user <image> go <|im_end|> <|im_start|> assistant"
    full_text = prompt_text + " <answer>UP</answer> <|im_end|>"
    batch = processor(text=[full_text], images=[img], padding=True)

    # Pass a deliberately mismatched reply_text so build_reply_labels exercises the prompt-prefix fallback.
    labels = build_reply_labels(
        processor, batch["input_ids"], batch["attention_mask"], [prompt_text], ["<mismatch>"], [img],
    )
    prompt_len = processor(text=[prompt_text], images=[img], padding=False)["input_ids"].shape[1]
    assert (labels[0, :prompt_len] == -100).all()
    assert labels[0, prompt_len:].tolist() == batch["input_ids"][0, prompt_len:].tolist()


def test_caps_and_upsampling_reuse_matches_text_sft():
    vlm_records = [
        _make_record("f.png", action="A", context="battle", task_id="firered-badge", step=i) for i in range(5)
    ] + [
        _make_record("f.png", action="UP", context="overworld", task_id="firered-downstairs", step=10),
    ]
    capped = apply_caps(vlm_records, {("battle", "A"): 2}, seed=0)
    assert sum(1 for r in capped if r["context"] == "battle" and r["action"] == "A") == 2
    assert sum(1 for r in capped if r["context"] == "overworld" and r["action"] == "UP") == 1

    upsampled = apply_upsampling(capped, {"firered-downstairs": 4})
    assert sum(1 for r in upsampled if r["task_id"] == "firered-downstairs") == 4
    assert len(upsampled) == 2 + 4

    # Text SFT records (no top-level "action" key) continue to work identically.
    text_records = [
        {"context": "battle", "messages": [{"role": "assistant", "content": "A"}]} for _ in range(4)
    ]
    assert len(apply_caps(text_records, {("battle", "A"): 2}, seed=0)) == 2


def test_wilson_ci_and_eval_json_schema_and_splits():
    lo, hi = wilson_ci(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    assert wilson_ci(0, 0) == (0.0, 0.0)
    assert wilson_ci(10, 10)[1] == pytest.approx(1.0)
    assert wilson_ci(0, 10)[0] == pytest.approx(0.0)

    predictions = [
        {"step": 1, "context": "overworld", "task_id": "t1", "expected": "UP", "predicted": "UP", "correct": True, "raw_output": "<answer>UP</answer>"},
        {"step": 2, "context": "overworld", "task_id": "t1", "expected": "UP", "predicted": "DOWN", "correct": False, "raw_output": "<answer>DOWN</answer>"},
        {"step": 3, "context": "battle", "task_id": "t2", "expected": "A", "predicted": "A", "correct": True, "raw_output": "<answer>A</answer>"},
        {"step": 4, "context": "dialogue", "task_id": "t2", "expected": "B", "predicted": "<invalid>", "correct": False, "raw_output": "dunno"},
    ]
    train_records = [_make_record("f.png", action="A"), _make_record("f.png", action="A"), _make_record("f.png", action="UP")]
    result = summarize_eval(predictions, train_records=train_records)

    assert result["overall_accuracy"] == pytest.approx(0.5)
    assert result["accuracy"]["all"] == pytest.approx(0.5)
    assert result["accuracy"]["overworld"] == pytest.approx(0.5)
    assert result["accuracy"]["battle"] == pytest.approx(1.0)
    assert result["accuracy"]["dialogue"] == pytest.approx(0.0)
    assert set(result["splits"].keys()) >= {"overworld", "battle", "dialogue"}
    assert result["count"] == {"all": 4, "overworld": 2, "battle": 1, "dialogue": 1}
    assert result["overall_wilson_ci_95"] == list(wilson_ci(2, 4))
    assert result["splits"]["battle"]["wilson_ci_95"] == list(wilson_ci(1, 1))
    assert result["always_up_reference_accuracy"] == pytest.approx(ALWAYS_UP_REFERENCE)
    assert result["always_up_heldout_accuracy"] == pytest.approx(0.5)
    assert result["delta_vs_always_up_reference"] == pytest.approx(0.5 - ALWAYS_UP_REFERENCE)
    assert result["beats_always_up_reference"] is True
    assert result["majority_train_action"] == "A"
    assert result["majority_train_accuracy"] == pytest.approx(0.25)
    assert result["invalid_count"] == 1 and result["invalid_rate"] == pytest.approx(0.25)
    assert len(result["predictions"]) == 4


def test_evaluate_vlm_parses_greedy_outputs_and_restores_padding_side(tmp_path: Path):
    img_path = tmp_path / "f.png"
    Image.new("RGB", (240, 160), color=(5, 5, 5)).save(img_path)
    processor = FakeProcessor(image_tokens=2)

    # Pre-seed reply tokens in the fake tokenizer so FakeModel can emit them.
    tok_up = processor.tokenizer("<answer>UP</answer>")["input_ids"]
    tok_bad = processor.tokenizer("nonsense")["input_ids"]
    emitted = [tok_up, tok_bad]

    class FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"use_cache": False})()
            self._call = 0

        def generate(self, **kwargs: Any) -> torch.Tensor:
            input_ids = kwargs["input_ids"]
            rows = []
            for row in range(input_ids.shape[0]):
                gen = emitted[self._call]
                self._call += 1
                rows.append(torch.cat([input_ids[row], torch.tensor(gen, dtype=torch.long)]))
            width = max(r.shape[0] for r in rows)
            out = torch.zeros((len(rows), width), dtype=torch.long)
            for i, r in enumerate(rows):
                out[i, : r.shape[0]] = r
            return out

    records = [
        _make_record(str(img_path), action="UP", context="overworld", step=10),
        _make_record(str(img_path), action="A", context="battle", step=11),
    ]
    model = FakeModel()
    result = evaluate_vlm(model, processor, records, torch.device("cpu"), batch_size=2, frame_scale=4)
    assert processor.tokenizer.padding_side == "right"
    assert model.config.use_cache is False
    assert result["overall_accuracy"] == pytest.approx(0.5)
    assert result["predictions"][0]["predicted"] == "UP" and result["predictions"][0]["correct"] is True
    assert result["predictions"][1]["predicted"] == "<invalid>" and result["predictions"][1]["correct"] is False
    assert result["splits"]["dialogue"]["count"] == 0 and result["splits"]["dialogue"]["accuracy"] is None


def test_qwen3vl_lm_only_lora_freezes_vision_and_saves_vllm_compatible_adapter(tmp_path: Path):
    from peft import PeftModel
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    cfg = Qwen3VLConfig(
        text_config={
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 32,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "deepstack_visual_indexes": [],
        },
    )
    base = Qwen3VLForConditionalGeneration(cfg)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    model = apply_lm_lora(base, rank=16, alpha=32)

    trainable_names = [name for name, p in model.named_parameters() if p.requires_grad]
    assert len(trainable_names) == 2 * len(LORA_TARGETS)
    assert all("language_model" in name and "lora_" in name for name in trainable_names)
    assert not any("visual" in name or "vision" in name for name in trainable_names)

    input_ids = torch.randint(0, 100, (2, 10))
    labels = input_ids.clone()
    labels[:, :7] = -100
    loss = model(input_ids=input_ids, labels=labels).loss
    assert math.isfinite(loss.item())
    loss.backward()

    for name, p in model.named_parameters():
        if "visual" in name:
            assert p.grad is None
        elif p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all()

    adapter_dir = tmp_path / "adapter"
    model.save_pretrained(adapter_dir)
    acfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    assert acfg["r"] == 16 and acfg["lora_alpha"] == 32
    assert set(acfg["target_modules"]) == set(LORA_TARGETS)
    assert acfg["task_type"] == "CAUSAL_LM"

    reloaded = PeftModel.from_pretrained(Qwen3VLForConditionalGeneration(cfg), adapter_dir)
    assert isinstance(reloaded, PeftModel)
