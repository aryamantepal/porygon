"""Tests for the web replay bundle exporter (`evaluation/replay_export.py`, #65)."""

from __future__ import annotations

import filecmp
import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from agents.models import Message, ModelCall, ScriptedModel
from agents.protocol import Decision, Review
from agents.react import ReAct
from environments.gridworld import GridWorld, GridWorldConfig
from environments.protocol import ObservationMode, Press
from evaluation import replay_export
from evaluation.goals import Goal
from evaluation.replay_export import FORMAT, VERSION, export_replay
from evaluation.runner import Budgets, run


class ScriptedPlayer:
    """Deterministic player emitting actions, thoughts, and prompts; a None thought records no trace."""

    name = "scripted"

    def __init__(self, script: list[tuple[str | None, str | None]]) -> None:
        self._script = script
        self._idx = 0

    def mechanisms(self):
        return {"scripted": True}

    def start_trial(self, goal: str) -> None:
        self._idx = 0

    def decide(self, observation, legal_actions):
        key, thought = self._script[min(self._idx, len(self._script) - 1)]
        self._idx += 1
        prompt_sentinel = f"SECRET_PROMPT_SYSTEM_MESSAGE_STEP_{self._idx}"
        call = ModelCall(
            model="test-model",
            messages=[{"role": "system", "content": prompt_sentinel}, {"role": "user", "content": "SECRET_USER_PROMPT"}],
            output=f"RAW_MODEL_REPLY_{self._idx} Thought: {thought}\nAction: {key or 'INVALID'}",
            thinking=None,
            prompt_tokens=42,
            completion_tokens=11,
            latency_seconds=0.01,
        )
        trace = {"thought": thought} if thought is not None else None
        return Decision(action=Press(key) if key else None, trace=trace, calls=[call])

    def end_trial(self, outcome):
        return Review()


def _png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    return struct.unpack(">II", data[16:24])


GRIDWORLD_SCRIPT: list[tuple[str | None, str | None]] = [
    ("RIGHT", "Move right toward the person."),
    ("UP", "Try moving north into the wall."),  # wall bump: identical frame & progress
    ("UP", "Bump the wall a second time."),  # identical consecutive frame again
    (None, "Produced an invalid action."),  # invalid decision: reuses previous frame & progress
    ("DOWN", "Move down to line up with the person."),
    ("RIGHT", "Face the person at [3, 2]."),
    ("A", "Talk to the person."),
]


def _make_gridworld_run(run_dir: Path, script: list[tuple[str | None, str | None]] = GRIDWORLD_SCRIPT) -> Path:
    env = GridWorld(GridWorldConfig(mode=ObservationMode.BOTH))
    player = ScriptedPlayer(script)
    goal = Goal("talk-to-person", "Talk to the person in the house.", {"talked": True})
    run(
        run_dir=run_dir,
        env=env,
        player=player,
        goal=goal,
        budgets=Budgets(max_steps=20),
        trials=1,
        config={"environment": {"name": "gridworld", "mode": "both"}, "model": {"id": "test-model"}},
    )
    return run_dir


def test_export_replay_bundle_contract(tmp_path):
    run_dir = _make_gridworld_run(tmp_path / "run")
    out_dir = tmp_path / "bundle"
    payload = export_replay(run_dir, trial=0, out_dir=out_dir, scale=2)

    replay_path = out_dir / "replay.json"
    assert replay_path.is_file()
    raw_json = replay_path.read_text()
    data = json.loads(raw_json)
    assert data == payload

    assert data["format"] == FORMAT == "porygon-replay"
    assert data["version"] == VERSION == 1
    assert data["run"]["game"] == "gridworld"
    assert data["run"]["agent"] == "scripted"
    assert data["run"]["model"] == "test-model"
    assert data["run"]["trial"] == 0
    assert len(data["run"]["config_hash"]) == 64
    assert data["run"]["outcome"]["success"] is True
    assert data["run"]["outcome"]["reason"] == "goal_met"

    # Step count equals decision count in steps.jsonl
    records = [json.loads(line) for line in (run_dir / "trials/000/steps.jsonl").read_text().splitlines()]
    decisions = [r for r in records if r["kind"] == "decision"]
    assert len(data["steps"]) == len(decisions) == 7
    assert [s["i"] for s in data["steps"]] == list(range(len(decisions)))

    # Reasoning is the recorded thought; prompts and raw replies are excluded
    for step, record in zip(data["steps"], decisions):
        assert step["reasoning"] == record["decision"]["trace"]["thought"]
        assert set(step) == {"i", "frame", "action", "reasoning", "progress"}
    assert "SECRET_PROMPT_SYSTEM_MESSAGE" not in raw_json
    assert "SECRET_USER_PROMPT" not in raw_json
    assert "RAW_MODEL_REPLY" not in raw_json

    # All frame paths exist on disk and identical consecutive frames share one file
    for step in data["steps"]:
        assert step["frame"] is not None
        assert (out_dir / step["frame"]).is_file()

    # Steps 0, 1, 2, 3 all show player at (2, 1) (wall bumps + invalid decision) -> single deduplicated file
    assert data["steps"][0]["frame"] == data["steps"][1]["frame"] == data["steps"][2]["frame"] == data["steps"][3]["frame"]
    # Step 4 moved to (2, 2) -> distinct frame file
    assert data["steps"][4]["frame"] != data["steps"][3]["frame"]
    # Invalid decision keeps null action and previous progress
    assert data["steps"][3]["action"] is None
    assert data["steps"][3]["progress"] == data["steps"][2]["progress"]
    assert data["steps"][6]["progress"]["talked"] is True

    # Fewer files written on disk than total steps because consecutive duplicates share a file
    written_frames = list((out_dir / "frames").iterdir())
    assert len(written_frames) < len(data["steps"])


def test_decision_without_trace_exports_no_reasoning(tmp_path):
    # Every decision lacks a trace; the raw reply in calls[-1].output must not stand in for reasoning.
    script = [(key, None) for key, _ in GRIDWORLD_SCRIPT]
    run_dir = _make_gridworld_run(tmp_path / "run", script)
    out_dir = tmp_path / "bundle"
    data = export_replay(run_dir, trial=0, out_dir=out_dir)

    assert len(data["steps"]) == len(script)
    assert all(step["reasoning"] == "" for step in data["steps"])
    assert "RAW_MODEL_REPLY" not in (out_dir / "replay.json").read_text()


def test_outcome_keeps_only_whitelisted_keys(tmp_path):
    run_dir = _make_gridworld_run(tmp_path / "run")
    outcome_path = run_dir / "trials/000/outcome.json"
    outcome = json.loads(outcome_path.read_text())
    outcome["private_note"] = "SECRET_OUTCOME_FIELD"
    outcome["levels"] = [{"task_id": "a", "met": True, "steps": 3, "notes": "SECRET_LEVEL_FIELD"}]
    outcome_path.write_text(json.dumps(outcome))

    data = export_replay(run_dir, trial=0, out_dir=tmp_path / "bundle")
    assert set(data["run"]["outcome"]) <= set(replay_export.OUTCOME_KEYS)
    assert "trial" not in data["run"]["outcome"]
    assert data["run"]["outcome"]["levels"] == [{"task_id": "a", "met": True, "steps": 3}]
    assert "SECRET" not in json.dumps(data)


def _png_chunk(kind: bytes, body: bytes) -> bytes:
    full = kind + body
    return struct.pack(">I", len(body)) + full + struct.pack(">I", zlib.crc32(full) & 0xFFFFFFFF)


def _encode_png(pixels: list[list[tuple[int, int, int]]], filters: list[int]) -> bytes:
    """Encode an RGB image, filtering row y with `filters[y]` (PNG filter types 0-4)."""
    bpp, width = 3, len(pixels[0])
    stride = width * bpp
    raw_rows = [bytes(c for px in row for c in px) for row in pixels]
    prev = bytes(stride)
    body = bytearray()
    for raw, filt in zip(raw_rows, filters):
        out = bytearray()
        for i in range(stride):
            left = raw[i - bpp] if i >= bpp else 0
            up = prev[i]
            up_left = prev[i - bpp] if i >= bpp else 0
            predictor = [0, left, up, (left + up) >> 1, replay_export._paeth(left, up, up_left)][filt]
            out.append((raw[i] - predictor) & 0xFF)
        body.append(filt)
        body.extend(out)
        prev = raw
    header = struct.pack(">IIBBBBB", width, len(pixels), 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(bytes(body)))
        + _png_chunk(b"IEND", b"")
    )


def _pixel(x: int, y: int) -> tuple[int, int, int]:
    # Values that vary along both axes and wrap, so every predictor and the & 0xFF path matter.
    return ((x * 53 + y * 17) % 256, (x * 7 + y * 91 + 200) % 256, (x * y * 29 + 13) % 256)


def test_png_fallback_decodes_every_filter_type_and_downscales_pixels():
    width, height = 6, 10
    pixels = [[_pixel(x, y) for x in range(width)] for y in range(height)]
    filters = [0, 1, 2, 3, 4, 4, 3, 2, 1, 0]
    png = _encode_png(pixels, filters)

    decoded = replay_export._decode_png(png)
    assert decoded is not None
    dec_width, color_type, bpp, rows = decoded
    assert (dec_width, color_type, bpp, len(rows)) == (width, 2, 3, height)
    for y, row in enumerate(rows):
        assert bytes(row) == bytes(c for px in pixels[y] for c in px), f"row {y} (filter {filters[y]})"

    small = replay_export._downscale_png_bytes(png, 2)
    small_decoded = replay_export._decode_png(small)
    assert small_decoded is not None
    small_width, _, _, small_rows = small_decoded
    assert (small_width, len(small_rows)) == (3, 5)
    for ny, row in enumerate(small_rows):
        expected = bytes(c for nx in range(3) for c in _pixel(nx * 2, ny * 2))
        assert bytes(row) == expected


def test_png_fallback_export_sizes(tmp_path, monkeypatch):
    run_dir = _make_gridworld_run(tmp_path / "run")
    monkeypatch.setattr(replay_export, "_has_pillow", lambda: (None, False))

    out_dir = tmp_path / "bundle_png"
    data = export_replay(run_dir, trial=0, out_dir=out_dir, scale=2)
    first_frame = out_dir / data["steps"][0]["frame"]
    assert first_frame.suffix == ".png"
    # GridWorld house map is 7*8 x 5*8 = 56x40; scale=2 -> 28x20
    assert _png_size(first_frame) == (28, 20)

    # The default scale keeps frames at full size (FireRed's 240x160 dialogue stays readable)
    out_dir_1x = tmp_path / "bundle_png_1x"
    data_1x = export_replay(run_dir, trial=0, out_dir=out_dir_1x)
    assert _png_size(out_dir_1x / data_1x["steps"][0]["frame"]) == (56, 40)


def test_cli_invocation_and_react_player(tmp_path):
    replies = iter([
        "Thought: Step right toward the person.\nAction: RIGHT",
        "Thought: Step down.\nAction: DOWN",
        "Thought: Turn to face the person.\nAction: RIGHT",
        "Thought: Talk to the person.\nAction: A",
    ])
    model = ScriptedModel(lambda messages: next(replies))
    player = ReAct(model)
    env = GridWorld(GridWorldConfig(mode=ObservationMode.BOTH))
    run_dir = tmp_path / "react_run"
    run(
        run_dir=run_dir,
        env=env,
        player=player,
        goal=Goal("talk", "Talk to the person.", {"talked": True}),
        budgets=Budgets(max_steps=10),
        config={"environment": {"name": "gridworld", "mode": "both"}, "model": {"id": "scripted"}},
    )
    out_dir = tmp_path / "cli_out"
    proc = subprocess.run(
        [sys.executable, "-m", "evaluation.replay_export", str(run_dir), "--trial", "0", "--out", str(out_dir), "--scale", "2"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads((out_dir / "replay.json").read_text())
    assert data["format"] == "porygon-replay"
    assert len(data["steps"]) == 4
    assert all((out_dir / s["frame"]).is_file() for s in data["steps"])
    assert data["steps"][0]["reasoning"] == "Step right toward the person."


def test_invalid_scale_raises(tmp_path):
    run_dir = _make_gridworld_run(tmp_path / "run")
    with pytest.raises(ValueError, match="scale"):
        export_replay(run_dir, trial=0, out_dir=tmp_path / "out", scale=0)


def test_committed_gridworld_fixture_is_valid_and_compact():
    fixture_dir = Path(__file__).resolve().parents[1] / "viewer-fixtures" / "gridworld"
    replay_path = fixture_dir / "replay.json"
    assert replay_path.is_file()
    data = json.loads(replay_path.read_text())
    assert data["format"] == FORMAT
    assert data["version"] == VERSION
    assert len(data["steps"]) > 0
    for step in data["steps"]:
        assert step["frame"] is not None
        assert (fixture_dir / step["frame"]).is_file()
    total_bytes = sum(p.stat().st_size for p in fixture_dir.rglob("*") if p.is_file())
    assert total_bytes < 1024 * 1024


def test_viewer_copy_of_gridworld_fixture_matches():
    root = Path(__file__).resolve().parents[1]
    fixture = root / "viewer-fixtures" / "gridworld"
    served = root / "viewer" / "public" / "replays" / "gridworld"
    fixture_files = sorted(p.relative_to(fixture) for p in fixture.rglob("*") if p.is_file())
    served_files = sorted(p.relative_to(served) for p in served.rglob("*") if p.is_file())
    assert fixture_files == served_files
    _, mismatch, errors = filecmp.cmpfiles(fixture, served, [str(p) for p in fixture_files], shallow=False)
    assert mismatch == [] and errors == []
