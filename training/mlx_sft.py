"""Run mlx_lm.lora with its loss mask corrected by one token.

    python -m training.mlx_sft -c experiments/rl40/mlx_sft_r16_pilot.yaml

mlx_lm's `default_loss` (mlx_lm 0.32.2, tuner/trainer.py) masks targets with
`steps <= lengths`, where a target's step is its token index. A sequence of length L has
tokens 0..L-1, so the mask also counts index L, the first padding token (id 0, "!" for Qwen).
On our records that adds one target per reply: 4 counted tokens for a 3-token reply
(action, <|im_end|>, \n), and the padding target costs about 24 nats under the base model, so
it dominates both the reported loss and the gradient (runs/check_mlx_mask.py shows it).
This launcher swaps in the same loss with `steps < lengths` and then runs mlx_lm.lora unchanged.
"""

from __future__ import annotations

import sys

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import lora
from mlx_lm.tuner import trainer


def reply_loss(model, batch, lengths):
    inputs = batch[:, :-1]
    targets = batch[:, 1:]
    logits = model(inputs)
    steps = mx.arange(1, targets.shape[1] + 1)  # the index of each target token
    mask = mx.logical_and(steps >= lengths[:, 0:1], steps < lengths[:, 1:])
    ce = nn.losses.cross_entropy(logits, targets) * mask
    ntoks = mask.sum()
    return ce.astype(mx.float32).sum() / ntoks, ntoks


def patch() -> None:
    for fn in (trainer.train, trainer.evaluate):
        if fn.__defaults__:
            fn.__defaults__ = tuple(reply_loss if d is trainer.default_loss else d for d in fn.__defaults__)
        if fn.__kwdefaults__:
            fn.__kwdefaults__ = {k: reply_loss if v is trainer.default_loss else v for k, v in fn.__kwdefaults__.items()}
    trainer.default_loss = reply_loss
    if hasattr(lora, "default_loss"):
        lora.default_loss = reply_loss


if __name__ == "__main__":
    patch()
    sys.argv[0] = "mlx_lm.lora"
    lora.main()
