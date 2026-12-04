"""Write the SFT records in mlx_lm.lora's chat layout, with the same caps and upsampling as training.sft.

    python -m training.mlx_data [--data runs/rl40/data] [--out runs/rl40/mlx_data]
        [--cap battle:A=1500] [--upsample firered-downstairs=8 ...] [--valid 200]

mlx_lm.lora reads train.jsonl and valid.jsonl from one directory, each line {"messages": [...]}.
valid.jsonl is a fixed-seed sample of the held-out records, for the validation loss only; held-out
action accuracy is measured separately on all of them (training.mlx_eval).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from training.sft import DEFAULT_UPSAMPLE, apply_caps, apply_upsampling, load_records, parse_caps, parse_upsample


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("runs/rl40/data"))
    p.add_argument("--out", type=Path, default=Path("runs/rl40/mlx_data"))
    p.add_argument("--cap", action="append", default=None, metavar="CONTEXT:ACTION=N")
    p.add_argument("--upsample", action="append", default=None, metavar="TASK_ID=N")
    p.add_argument("--valid", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    caps = parse_caps(args.cap if args.cap is not None else ["battle:A=1500"])
    upsample = parse_upsample(args.upsample if args.upsample is not None else DEFAULT_UPSAMPLE)
    train = apply_upsampling(apply_caps(load_records(args.data / "sft_train.jsonl"), caps, args.seed), upsample)
    random.Random(args.seed).shuffle(train)
    heldout = load_records(args.data / "sft_heldout.jsonl")
    valid = random.Random(args.seed).sample(heldout, min(args.valid, len(heldout)))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, records in (("train", train), ("valid", valid)):
        with (args.out / f"{name}.jsonl").open("w") as sink:
            sink.writelines(json.dumps({"messages": r["messages"]}) + "\n" for r in records)
    summary = {"train": len(train), "valid": len(valid), "caps": {f"{c}:{a}": n for (c, a), n in caps.items()}, "upsample": upsample,
               "train_by_task": dict(Counter(r["task_id"] for r in train).most_common()),
               "train_actions": dict(Counter(r["messages"][-1]["content"] for r in train).most_common())}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
