"""Replay bundles for structured-mode runs (#78), on the fake GBA.

A structured-mode run records no frames. `experiments.replay_check --frames-dir` replays its
steps and writes the screens, and `export_replay(replay_frames=...)` uses them. The bundle has
to match, step for step, the one exported from the same presses recorded live with frames.
"""

import pytest

from environments.protocol import ObservationMode
from evaluation.goals import Goal
from evaluation.replay_export import export_replay
from evaluation.runner import Budgets, run
from experiments.replay_check import replay, steps
from tests.test_firered_contract import make_env
from tests.test_replay_bundle import ScriptedPlayer

# Four presses and one invalid decision, which takes no step and keeps the screen it was given.
# The fake GBA moves only on RIGHT and paints its screen from x, so the screens differ and a frame
# taken one step too early or late would not match.
SCRIPT = [
    ("RIGHT", "Step right."),
    ("A", "Press A, which changes nothing here."),
    (None, "An invalid answer."),
    ("RIGHT", "Step right again."),
    ("RIGHT", "And again."),
]
NEVER = Goal("never", "A goal the script never meets.", {"badge_count": 8})


def _run(tmp_path, mode: ObservationMode):
    env, _ = make_env(tmp_path / mode.value, mode)
    run_dir = tmp_path / mode.value / "run"
    run(
        run_dir=run_dir,
        env=env,
        player=ScriptedPlayer(SCRIPT),
        goal=NEVER,
        budgets=Budgets(max_steps=4),
        config={"environment": {"name": "firered", "mode": mode.value}, "model": {"id": "test-model"}},
    )
    return run_dir


def _replay_frames(tmp_path, run_dir):
    """What `python -m experiments.replay_check <trial>/steps.jsonl --frames-dir DIR` does, on a fresh fake GBA."""
    env, _ = make_env(tmp_path / "replay", ObservationMode.BOTH)
    frames_dir = tmp_path / "replay" / "frames"
    frames_dir.mkdir()
    with (run_dir / "trials/000/steps.jsonl").open() as log:
        assert replay(env, steps(log), frames_dir=frames_dir) == 4
    return frames_dir


def test_structured_run_exports_the_frames_a_live_run_recorded(tmp_path):
    live = export_replay(_run(tmp_path, ObservationMode.BOTH), out_dir=tmp_path / "live")
    structured_run = _run(tmp_path, ObservationMode.STRUCTURED)
    assert not any((structured_run / "trials/000/frames").iterdir())

    # Without replayed frames a structured run still exports, with no pictures, as before.
    bare = export_replay(structured_run, out_dir=tmp_path / "bare")
    assert [step["frame"] for step in bare["steps"]] == [None] * len(SCRIPT)

    frames_dir = _replay_frames(tmp_path, structured_run)
    replayed = export_replay(structured_run, out_dir=tmp_path / "replayed", replay_frames=frames_dir)

    assert len(replayed["steps"]) == len(live["steps"]) == len(SCRIPT)
    assert replayed["steps"] == live["steps"]  # same frame paths, actions, reasoning and progress
    assert [step["progress"]["x"] for step in live["steps"]] == [6, 6, 6, 7, 8]
    assert len({step["frame"] for step in live["steps"]}) == 3
    for step in live["steps"]:
        assert (tmp_path / "replayed" / step["frame"]).read_bytes() == (tmp_path / "live" / step["frame"]).read_bytes()
    assert replayed["run"]["frames_source"] == "replay"
    assert "frames_source" not in live["run"]


def test_recorded_frames_win_over_replayed_ones(tmp_path):
    live_run = _run(tmp_path, ObservationMode.BOTH)
    without = export_replay(live_run, out_dir=tmp_path / "without")
    with_replay = export_replay(live_run, out_dir=tmp_path / "with", replay_frames=_replay_frames(tmp_path, live_run))
    assert with_replay == without


def test_a_replay_that_stopped_early_stops_the_export(tmp_path):
    structured_run = _run(tmp_path, ObservationMode.STRUCTURED)
    frames_dir = _replay_frames(tmp_path, structured_run)
    (frames_dir / "000005.png").unlink()  # the screen after the last step: what a replay that stopped at step 4 lacks
    with pytest.raises(FileNotFoundError, match="000005.png"):
        export_replay(structured_run, out_dir=tmp_path / "bundle", replay_frames=frames_dir)


def test_frames_from_a_longer_replay_are_refused(tmp_path):
    structured_run = _run(tmp_path, ObservationMode.STRUCTURED)
    frames_dir = _replay_frames(tmp_path, structured_run)
    (frames_dir / "000009.png").write_bytes((frames_dir / "000005.png").read_bytes())  # as if another trial ran longer
    with pytest.raises(ValueError, match="another trial"):
        export_replay(structured_run, out_dir=tmp_path / "bundle", replay_frames=frames_dir)
