"""Build vision-language SFT records (frame, goal, legal actions -> answer) from screen-action pairs (#98).

    python -m experiments.replay_check <trials/NNN/steps.jsonl> --frames-dir runs/vlm/frames --pairs runs/vlm/pairs.jsonl
    python -m training.vlm_data runs/vlm/pairs.jsonl [--config experiments/rl40/vlm_data_qwen3vl8b.json]
        [--teacher runs/vlm/teacher.jsonl] [--out runs/vlm/data]

The first command (#60) replays a trajectory and writes one pair per step: the frame before the
step, the structured snapshot, the legal actions, the presses and `get_progress()` after them.
This module turns those pairs into chat records for a vision-language model. The structured
snapshot is used only to filter and label, never shown to the model: the model sees the frame,
the goal and the legal actions.

The filters match `training.data`, so the text and frame models are trained on the same decisions:
a step is dropped when input was locked (`environments.roles.input_locked`), when its press left
the next snapshot identical (a no-op), or when it expanded to more than one press (a navigator
tool, not a button). The goal is the level of the `labels` chain the player was working on, and a
record is held out when its step is at or after `holdout_from`.

The reply is `<answer>BUTTON</answer>`. With `"reply": "tagged"` in the config, it is the
Odysseus format, `<perception>...</perception><reasoning>...</reasoning><answer>BUTTON</answer>`,
and every record needs a teacher label (a JSONL line `{"step", "perception", "reasoning"}`);
steps without one are dropped. A teacher label never changes the action.

Nothing is resized here: `frame_scale` in the config is for the trainer. Outputs go under `--out`
(runs/ is gitignored): `vlm_train.jsonl`, `vlm_heldout.jsonl`, `summary.json`.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from environments.roles import input_locked
from evaluation.goals import Chain, Goal
from training.data import chain_of, current_goal, level_steps

SYSTEM = ("You play a Game Boy Advance game by looking at its screen. Each turn you get the current "
          "screen, the goal and the legal actions, and you choose one action.")
ANSWER_ONLY = "Reply with <answer>ACTION</answer>, where ACTION is one of the legal actions."
TAGGED = ("Reply with <perception>what the screen shows</perception><reasoning>what to do next and why"
          "</reasoning><answer>ACTION</answer>, where ACTION is one of the legal actions.")
_ANSWER = re.compile(r"<answer>\s*([^<]*?)\s*</answer>", re.IGNORECASE)


def reply_text(action: str, teacher: Mapping[str, str] | None = None) -> str:
    """The assistant turn: the answer alone, or perception and reasoning before it."""
    if teacher is None:
        return f"<answer>{action}</answer>"
    return (f"<perception>{teacher['perception']}</perception>"
            f"<reasoning>{teacher['reasoning']}</reasoning><answer>{action}</answer>")


def parse_answer(reply: str, legal: Sequence[str]) -> str | None:
    """The action in the last `<answer>` of `reply`, or None when it is missing or not legal."""
    found = _ANSWER.findall(reply)
    if not found:
        return None
    action = found[-1].upper()
    return action if action in legal else None


def vlm_record(pair: Mapping[str, Any], goal: Goal, teacher: Mapping[str, str] | None = None) -> dict[str, Any]:
    """One chat record in the Qwen-VL layout: system, user (image, then text), assistant."""
    action = pair["presses"][0]["key"]
    legal = pair["legal_actions"]
    instruction = TAGGED if teacher is not None else ANSWER_ONLY
    text = f"Goal: {goal.text}\nLegal actions: {', '.join(legal)}\n{instruction}"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [{"type": "image", "image": pair["frame"]}, {"type": "text", "text": text}]},
            {"role": "assistant", "content": reply_text(action, teacher)},
        ],
        "step": pair["step"],
        "action": action,
        "legal_actions": legal,
        "task_id": goal.task_id,
        "context": (pair.get("state") or {}).get("context"),
        "teacher": teacher is not None,
    }


def select(pairs: Sequence[Mapping[str, Any]], chain: Chain, holdout_from: int, *, tagged: bool = False,
           teacher: Mapping[int, Mapping[str, str]] | None = None, keep_locked: bool = False,
           keep_noops: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter[str]]:
    """Records split into train and held-out, and a count of the steps dropped, by reason."""
    teacher = teacher or {}
    met = level_steps([pair["progress"] for pair in pairs], chain)
    train: list[dict[str, Any]] = []
    heldout: list[dict[str, Any]] = []
    dropped: Counter[str] = Counter()
    for index, pair in enumerate(pairs):
        goal = current_goal(index, chain, met)
        nxt = pairs[index + 1] if index + 1 < len(pairs) else None
        if goal is None:
            dropped["after_last_level"] += 1
        elif not pair.get("frame"):
            dropped["no_frame"] += 1
        elif len(pair["presses"]) != 1:
            dropped["expansion"] += 1
        elif not keep_locked and input_locked(pair.get("state")):
            dropped["locked"] += 1
        elif not keep_noops and nxt is not None and nxt.get("state") == pair.get("state"):
            dropped["noop"] += 1
        elif tagged and pair["step"] not in teacher:
            dropped["no_teacher"] += 1
        else:
            record = vlm_record(pair, goal, teacher.get(pair["step"]) if tagged else None)
            (heldout if pair["step"] >= holdout_from else train).append(record)
    return train, heldout, dropped


def summarize(train: Sequence[Mapping[str, Any]], heldout: Sequence[Mapping[str, Any]], dropped: Counter[str],
              config: Mapping[str, Any]) -> dict[str, Any]:
    """Counts, action distributions, and the train-majority action's accuracy on held-out."""
    train_actions = Counter(r["action"] for r in train)
    held_actions = Counter(r["action"] for r in heldout)
    majority = train_actions.most_common(1)[0][0] if train_actions else None
    return {
        "config": dict(config),
        "train": len(train),
        "heldout": len(heldout),
        "dropped": dict(dropped),
        "train_actions": dict(train_actions.most_common()),
        "heldout_actions": dict(held_actions.most_common()),
        "majority_action": majority,
        "majority_heldout_accuracy": held_actions[majority] / len(heldout) if heldout and majority else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pairs", type=Path, help="experiments.replay_check --pairs output (with --frames-dir)")
    parser.add_argument("--config", type=Path, default=Path("experiments/rl40/vlm_data_qwen3vl8b.json"))
    parser.add_argument("--teacher", type=Path, help="JSONL of {step, perception, reasoning}; needed when reply is tagged")
    parser.add_argument("--out", type=Path, default=Path("runs/vlm/data"))
    parser.add_argument("--keep-locked", action="store_true")
    parser.add_argument("--keep-noops", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    tagged = config.get("reply", "answer") == "tagged"
    teacher = {}
    if args.teacher is not None:
        teacher = {line["step"]: line for line in map(json.loads, args.teacher.open())}
    if tagged and not teacher:
        raise SystemExit('reply is "tagged" but no --teacher labels were given')
    pairs = [json.loads(line) for line in args.pairs.open()]
    train, heldout, dropped = select(pairs, chain_of(Path(config["labels"])), config["holdout_from"], tagged=tagged,
                                     teacher=teacher, keep_locked=args.keep_locked, keep_noops=args.keep_noops)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, records in (("vlm_train", train), ("vlm_heldout", heldout)):
        with (args.out / f"{name}.jsonl").open("w") as sink:
            sink.writelines(json.dumps(r) + "\n" for r in records)
    summary = summarize(train, heldout, dropped, config)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
