"""Frame export from a replay (#60), on the fake GBA: frames match what a live run saw, pairs carry labels."""

import io
import json

import pytest

from environments.protocol import Press
from experiments.replay_check import replay, steps
from tests.test_firered_contract import make_env

PRESSES = ["RIGHT", "A", "DOWN"]


def _record_live(env):
    """Play PRESSES live; the frames seen before each press, and a runner-style steps.jsonl."""
    env.reset()
    frames, lines = [], []
    for step, key in enumerate(PRESSES):
        frames.append(env.observe().frame.to_png())
        env.step(Press(key))
        lines.append(json.dumps({"kind": "decision", "step": step + 1, "expansion": [{"key": key, "hold_frames": None}],
                                 "progress": dict(env.get_progress())}))
    return frames, lines


def test_replayed_frames_are_byte_identical_and_pairs_are_labelled(tmp_path):
    env, _ = make_env(tmp_path)
    live, lines = _record_live(env)
    pairs = io.StringIO()
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    assert replay(env, steps(["{\"kind\": \"reset\", \"step\": 0}"] + lines), frames_dir=frames_dir, pairs=pairs) == 3
    assert [(frames_dir / f"{step:06d}.png").read_bytes() for step in (1, 2, 3)] == live
    records = [json.loads(line) for line in pairs.getvalue().splitlines()]
    assert [r["presses"][0]["key"] for r in records] == PRESSES
    assert all("RIGHT" in r["legal_actions"] and r["state"] is not None for r in records)


def test_play_log_lines_are_read_and_a_mismatch_stops_the_replay(tmp_path):
    env, _ = make_env(tmp_path)
    env.reset()
    env.step(Press("RIGHT"))
    good = dict(env.get_progress())
    log = [json.dumps({"step": 0, "action": "RIGHT", "progress": good}),
           json.dumps({"step": 1, "action": "RIGHT", "progress": {**good, "x": -1}})]
    with pytest.raises(SystemExit, match="step 1"):
        replay(env, steps(log))
