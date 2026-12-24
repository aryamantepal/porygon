"""Export a recorded trial from `evaluation.runner` as a compact web replay bundle.

    uv run python -m evaluation.replay_export runs/<run> --trial 0 --out replay/<name>/

Writes `<out>/replay.json` (`porygon-replay` v1) plus deduplicated frames under
`<out>/frames/NNNNNN.webp` (`.png` when Pillow, in the `replay` dependency group,
or its WebP support is unavailable). Prompts and raw model calls are stripped;
each step keeps only the post-press frame path, action, the agent's recorded
reasoning, and post-step `get_progress()`. The outcome keeps a fixed set of keys.
Reflexion's reflections and Voyager's skill programs are listed once under `run`, and
steps refer to them.

A structured-mode run records no frames. Replay it first to regenerate them, then
point the exporter at them (#78):

    uv run python -m experiments.replay_check runs/<run>/trials/000/steps.jsonl --frames-dir /tmp/frames-000
    uv run python -m evaluation.replay_export runs/<run> --trial 0 --out replay/<name>/ --replay-frames /tmp/frames-000

`replay_check` stops at the first step whose `get_progress()` differs from the log,
so a frame past that step never exists and the export stops instead of mixing in
frames from another course of the game.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import zlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from evaluation.trace import programs, reflections_through

FORMAT = "porygon-replay"
VERSION = 1

# The outcome fields a bundle may carry; anything else in outcome.json stays out.
OUTCOME_KEYS = (
    "success",
    "reason",
    "steps",
    "decisions",
    "invalid_decisions",
    "model_calls",
    "prompt_tokens",
    "completion_tokens",
    "wall_seconds",
    "frames",
    "final_progress",
    "levels_reached",
    "levels",
)
LEVEL_KEYS = ("task_id", "met", "steps", "decisions", "model_calls", "reason")
REFLECTION_KEYS = ("id", "written_after_trial", "failure", "text")
PROGRAM_KEYS = ("name", "attempt", "source", "definitions", "calls", "error")
EVENT_KEYS = ("why", "task", "explain", "error", "reason", "result")


def _reasoning(decision: Mapping[str, Any]) -> str:
    """What the agent recorded as its reasoning: `trace.thought`, else the `trace.events` text.

    Unlike `evaluation.trace.reasoning`, this never falls back to the raw model reply,
    which can carry prompt echoes or hidden reasoning the bundle must not publish.
    """
    trace = decision.get("trace")
    if not isinstance(trace, Mapping):
        return ""
    thought = trace.get("thought")
    if isinstance(thought, str) and thought:
        return thought
    said = []
    for event in trace.get("events") or []:
        if not isinstance(event, Mapping):
            continue
        for key in EVENT_KEYS:
            if event.get(key):
                said.append(f"[{event.get('type', 'event')}] {event[key]}")
                break
    return " / ".join(said)


def _reflections(run_dir: Path, trial: int, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The reflections this trial had in context, then the one written after it."""
    shown = {id for step in steps for id in step.get("reflections", ())}
    return [
        {key: reflection[key] for key in REFLECTION_KEYS}
        for id, reflection in reflections_through(run_dir, trial).items()
        if id in shown or reflection["written_after_trial"] == trial
    ]


def _has_pillow() -> tuple[Any, bool]:
    """Return `(PIL.Image, webp_supported)` or `(None, False)` when Pillow is absent."""
    try:
        from PIL import Image, features  # type: ignore[import-not-found]
    except ImportError:
        return None, False
    return Image, bool(features.check("webp"))


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _decode_png(data: bytes) -> tuple[int, int, int, list[bytearray]] | None:
    """`(width, color_type, bpp, rows)` for an 8-bit, non-interlaced RGB/RGBA PNG, else None."""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat = bytearray()
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        kind = data[pos + 4 : pos + 8]
        chunk_data = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR" and len(chunk_data) == 13:
            width, height, bit_depth, color_type, _, _, interlace = struct.unpack(">IIBBBBB", chunk_data)
        elif kind == b"IDAT":
            idat.extend(chunk_data)
        elif kind == b"IEND":
            break

    if bit_depth != 8 or interlace != 0 or color_type not in (2, 6) or width == 0 or height == 0:
        return None

    bpp = 3 if color_type == 2 else 4
    stride = width * bpp
    try:
        raw = zlib.decompress(bytes(idat))
    except zlib.error:
        return None
    if len(raw) < height * (stride + 1):
        return None

    rows: list[bytearray] = []
    prev = bytearray(stride)
    idx = 0
    for _ in range(height):
        filt = raw[idx]
        idx += 1
        scan = bytearray(raw[idx : idx + stride])
        idx += stride
        if filt == 1:
            for i in range(bpp, stride):
                scan[i] = (scan[i] + scan[i - bpp]) & 0xFF
        elif filt == 2:
            for i in range(stride):
                scan[i] = (scan[i] + prev[i]) & 0xFF
        elif filt == 3:
            for i in range(stride):
                left = scan[i - bpp] if i >= bpp else 0
                scan[i] = (scan[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif filt == 4:
            for i in range(stride):
                left = scan[i - bpp] if i >= bpp else 0
                up = prev[i]
                up_left = prev[i - bpp] if i >= bpp else 0
                scan[i] = (scan[i] + _paeth(left, up, up_left)) & 0xFF
        elif filt != 0:
            return None
        rows.append(scan)
        prev = scan
    return width, color_type, bpp, rows


def _downscale_png_bytes(data: bytes, scale: int) -> bytes:
    """Nearest-neighbour downscale for standard 8-bit RGB/RGBA PNGs without Pillow."""
    if scale <= 1:
        return data
    decoded = _decode_png(data)
    if decoded is None:
        return data
    width, color_type, bpp, rows = decoded
    height = len(rows)
    new_w = max(1, width // scale)
    new_h = max(1, height // scale)
    out_scanlines = bytearray()
    for ny in range(new_h):
        src_row = rows[ny * scale]
        out_scanlines.append(0)
        for nx in range(new_w):
            src_x = nx * scale * bpp
            out_scanlines.extend(src_row[src_x : src_x + bpp])

    def png_chunk(kind: bytes, body: bytes) -> bytes:
        full = kind + body
        return struct.pack(">I", len(body)) + full + struct.pack(">I", zlib.crc32(full) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", new_w, new_h, 8, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", header)
        + png_chunk(b"IDAT", zlib.compress(bytes(out_scanlines)))
        + png_chunk(b"IEND", b"")
    )


def _encode_frame(png_bytes: bytes, scale: int) -> tuple[bytes, str]:
    """Downscale `png_bytes` by `scale` (nearest-neighbour) and encode as WebP or PNG."""
    Image, webp_ok = _has_pillow()
    if Image is None:
        return _downscale_png_bytes(png_bytes, scale), "png"

    with Image.open(io.BytesIO(png_bytes)) as img:
        if scale > 1:
            new_size = (max(1, img.width // scale), max(1, img.height // scale))
            img = img.resize(new_size, Image.Resampling.NEAREST)
        buf = io.BytesIO()
        if webp_ok:
            img.save(buf, format="WEBP", lossless=True)
            return buf.getvalue(), "webp"
        img.save(buf, format="PNG", optimize=True)
        return buf.getvalue(), "png"


def _game_name(config: Mapping[str, Any]) -> str:
    env = config.get("environment")
    if isinstance(env, Mapping) and env.get("name"):
        return str(env["name"])
    if isinstance(env, str) and env:
        return env
    if config.get("game"):
        return str(config["game"])
    return "unknown"


def _agent_name(config: Mapping[str, Any]) -> str:
    if config.get("agent"):
        return str(config["agent"])
    agent_cfg = config.get("agent_config")
    if isinstance(agent_cfg, Mapping) and agent_cfg.get("name"):
        return str(agent_cfg["name"])
    return "unknown"


def _model_id(config: Mapping[str, Any]) -> str | None:
    model = config.get("model")
    if isinstance(model, Mapping):
        value = model.get("id")
        return str(value) if value is not None else None
    return str(model) if model is not None else None


def _goal_text(config: Mapping[str, Any]) -> str | None:
    goal = config.get("goal")
    if isinstance(goal, Mapping):
        if goal.get("text"):
            return str(goal["text"])
        if isinstance(goal.get("chain"), list) and goal["chain"]:
            texts = [str(item.get("text", "")).strip() for item in goal["chain"] if isinstance(item, Mapping)]
            joined = " -> ".join(t for t in texts if t)
            return joined or None
    return None


def _action_label(action: Any) -> str | None:
    if action is None:
        return None
    if isinstance(action, Mapping) and "key" in action:
        return str(action["key"])
    return str(action)


def _load_outcome(trial_dir: Path, records: list[dict[str, Any]], step_count: int) -> dict[str, Any]:
    outcome_path = trial_dir / "outcome.json"
    if outcome_path.is_file():
        data = json.loads(outcome_path.read_text())
        if isinstance(data, dict):
            outcome = {k: data[k] for k in OUTCOME_KEYS if k in data}
            if isinstance(outcome.get("levels"), list):
                outcome["levels"] = [
                    {k: level[k] for k in LEVEL_KEYS if k in level}
                    for level in outcome["levels"]
                    if isinstance(level, Mapping)
                ]
            return outcome
    for record in reversed(records):
        if record.get("kind") == "trial_end":
            return {
                "success": bool(record.get("success", False)),
                "reason": str(record.get("reason", "")),
                "steps": step_count,
            }
    return {"success": False, "reason": "incomplete", "steps": step_count}


def _replayed_frame(replay_frames: Path, record: Mapping[str, Any]) -> Path:
    """The regenerated screen a decision left, from `experiments.replay_check --frames-dir`.

    A decision record's `step` counts the environment steps taken so far (after its own
    press, if it had one), and `replay_check` names the screen before step N as N, so the
    screen after `step` steps is file `step + 1`.
    """
    path = replay_frames / f"{int(record['step']) + 1:06d}.png"
    if not path.is_file():
        raise FileNotFoundError(
            f"no replayed frame {path.name} for the decision at step {record['step']}: the replay stopped early "
            "(a progress mismatch or --limit), or the frames directory is from another trial"
        )
    return path


def _check_replay_ends_here(replay_frames: Path, last_step: int) -> None:
    """A replay of this trial ends with the screen after its last step; a longer one is another trial's."""
    numbers = [int(path.stem) for path in replay_frames.glob("*.png") if path.stem.isdigit()]
    if numbers and max(numbers) != last_step + 1:
        raise ValueError(
            f"{replay_frames} runs to frame {max(numbers):06d}, but this trial ends at step {last_step}: "
            "it looks like the replay of another trial"
        )


def export_replay(
    run_dir: Path,
    *,
    trial: int = 0,
    out_dir: Path,
    scale: int = 1,
    replay_frames: Path | None = None,
) -> dict[str, Any]:
    """Export one recorded trial into `<out_dir>/replay.json` and `<out_dir>/frames/`.

    One step per decision; each step's frame is the screen after that press. The reset
    frame is not a step: the viewer opens on the screen after the first press.
    `scale` 1 keeps 240x160 FireRed frames at full size so dialogue stays readable.

    `replay_frames` is a directory written by `experiments.replay_check --frames-dir` for
    this trial. A decision that recorded no frame (a structured-mode run) takes its screen
    from there, and `run.frames_source` says so. Recorded frames always win.
    """
    if scale < 1:
        raise ValueError(f"scale must be an integer >= 1, got {scale}")

    config_path = run_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing config.json in {run_dir}")
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes.decode("utf-8"))
    config_hash = hashlib.sha256(config_bytes).hexdigest()

    trial_dir = run_dir / "trials" / f"{trial:03d}"
    steps_path = trial_dir / "steps.jsonl"
    if not steps_path.is_file():
        raise FileNotFoundError(f"missing steps.jsonl for trial {trial} in {trial_dir}")

    records = [json.loads(line) for line in steps_path.read_text().splitlines() if line.strip()]

    out_dir.mkdir(parents=True, exist_ok=True)
    frames_out = out_dir / "frames"
    frames_out.mkdir(parents=True, exist_ok=True)

    last_progress: dict[str, Any] = {}
    last_src_frame: str | None = None
    prev_raw_hash: str | None = None
    prev_out_hash: str | None = None
    prev_frame_rel: str | None = None
    steps: list[dict[str, Any]] = []
    replayed = 0
    last_step = 0
    written: list[dict[str, Any]] = []  # every skill program so far; steps refer to them by index

    for record in records:
        kind = record.get("kind")
        if kind == "reset":
            if isinstance(record.get("progress"), Mapping):
                last_progress = dict(record["progress"])
            obs = record.get("observation")
            if isinstance(obs, Mapping) and obs.get("frame"):
                last_src_frame = str(obs["frame"])
            continue
        if kind != "decision":
            continue

        step_index = len(steps)
        decision = record.get("decision") or {}
        action = _action_label(decision.get("action"))
        reasoning = _reasoning(decision)

        if isinstance(record.get("progress"), Mapping):
            progress = dict(record["progress"])
            last_progress = progress
        else:
            progress = dict(last_progress)

        obs = record.get("observation")
        src_frame_rel = str(obs["frame"]) if isinstance(obs, Mapping) and obs.get("frame") else last_src_frame
        if isinstance(obs, Mapping) and obs.get("frame"):
            last_src_frame = src_frame_rel

        src_frame_path = trial_dir / src_frame_rel if src_frame_rel is not None else None
        if src_frame_path is None and replay_frames is not None:
            src_frame_path = _replayed_frame(replay_frames, record)
            replayed += 1
            last_step = int(record["step"])

        frame_rel: str | None = None
        if src_frame_path is not None:
            if src_frame_path.is_file():
                raw_bytes = src_frame_path.read_bytes()
                raw_hash = hashlib.sha256(raw_bytes).hexdigest()
                if raw_hash == prev_raw_hash and prev_frame_rel is not None:
                    frame_rel = prev_frame_rel
                else:
                    out_bytes, ext = _encode_frame(raw_bytes, scale)
                    out_hash = hashlib.sha256(out_bytes).hexdigest()
                    if out_hash == prev_out_hash and prev_frame_rel is not None:
                        frame_rel = prev_frame_rel
                    else:
                        frame_rel = f"frames/{step_index:06d}.{ext}"
                        (out_dir / frame_rel).write_bytes(out_bytes)
                        prev_frame_rel = frame_rel
                        prev_out_hash = out_hash
                    prev_raw_hash = raw_hash

        entry: dict[str, Any] = {
            "i": step_index,
            "frame": frame_rel,
            "action": action,
            "reasoning": reasoning,
            "progress": progress,
        }
        trace = decision.get("trace") or {}
        if "reflections_in_context" in trace:
            entry["reflections"] = list(trace["reflections_in_context"])
        if new := programs(decision):
            entry["programs_written"] = list(range(len(written), len(written) + len(new)))
            written += [{key: program[key] for key in PROGRAM_KEYS if key in program} for program in new]
        # `trace.skill` names the program this press came from: always the last one written
        if trace.get("skill") and written and written[-1].get("name") == trace["skill"]:
            entry["program_running"] = len(written) - 1
        steps.append(entry)

    if replayed:
        _check_replay_ends_here(replay_frames, last_step)

    outcome = _load_outcome(trial_dir, records, step_count=len(steps))
    run_meta: dict[str, Any] = {
        "game": _game_name(config),
        "agent": _agent_name(config),
        "model": _model_id(config),
        "config_hash": config_hash,
        "trial": trial,
        "outcome": outcome,
    }
    if config.get("task_id"):
        run_meta["task_id"] = str(config["task_id"])
    goal_text = _goal_text(config)
    if goal_text:
        run_meta["goal"] = goal_text
    if replayed:
        run_meta["frames_source"] = "replay"
    if any("reflections" in step for step in steps):
        run_meta["reflections_enabled"] = bool((config.get("mechanisms") or {}).get("reflections", True))
        run_meta["reflections"] = _reflections(run_dir, trial, steps)
    if written:
        run_meta["programs"] = written

    payload: dict[str, Any] = {
        "format": FORMAT,
        "version": VERSION,
        "run": run_meta,
        "steps": steps,
    }
    (out_dir / "replay.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a recorded trial into a compact web replay bundle.")
    parser.add_argument("run_dir", type=Path, help="Run directory created by evaluation.runner")
    parser.add_argument("--trial", type=int, default=0, help="Trial index to export (default: 0)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for replay.json and frames/")
    parser.add_argument(
        "--scale",
        type=int,
        default=1,
        help="Integer nearest-neighbour downscale factor (default: 1, which keeps 240x160 FireRed dialogue readable)",
    )
    parser.add_argument(
        "--replay-frames",
        type=Path,
        help="Frames from `experiments.replay_check <trial>/steps.jsonl --frames-dir DIR`, for steps that recorded "
        "none (structured-mode runs)",
    )
    args = parser.parse_args()

    payload = export_replay(
        args.run_dir, trial=args.trial, out_dir=args.out, scale=args.scale, replay_frames=args.replay_frames
    )
    unique_frames = len({s["frame"] for s in payload["steps"] if s["frame"] is not None})
    print(f"exported {len(payload['steps'])} steps ({unique_frames} unique frames) to {args.out}")


if __name__ == "__main__":
    main()
