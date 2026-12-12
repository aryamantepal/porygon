"""Replay a recorded trajectory through the adapter. Slow (minutes), so it runs only on request.

    PORYGON_ROM=roms/firered.gba PORYGON_STATE=saves/start.state \\
    PORYGON_TRAJECTORY=path/to/trajectory.jsonl uv run pytest tests/test_firered_trajectory.py

The trajectory is the one a run of `experiments/play.py` wrote from PORYGON_STATE: a JSON line per step with
the action and the `get_progress()` after it. A snapshot fix must change what the adapter reports, never what the
game does, so the replay must give the recorded progress at every step (`experiments/replay_check.py` does the
same check without pytest). It also holds every snapshot to invariants the issues in the FireRed adapter's
history broke. PORYGON_TRAJECTORY_STEPS limits the replay to its first steps.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from environments.protocol import ObservationMode, Press

ROM, STATE, TRAJECTORY = (os.environ.get(name) for name in ("PORYGON_ROM", "PORYGON_STATE", "PORYGON_TRAJECTORY"))
pytestmark = pytest.mark.skipif(not (ROM and STATE and TRAJECTORY), reason="needs PORYGON_ROM, PORYGON_STATE and PORYGON_TRAJECTORY")


DELTA = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}


def test_a_replay_keeps_the_game_on_its_recorded_course_and_every_snapshot_consistent():
    from environments.pokemon_firered import FireRedConfig, FireRedEnv

    env = FireRedEnv(FireRedConfig(Path(ROM), Path(STATE), ObservationMode.STRUCTURED))
    env.reset()
    limit = int(os.environ.get("PORYGON_TRAJECTORY_STEPS", "0")) or None
    previous = free = first_press = None
    for line in Path(TRAJECTORY).read_text().splitlines()[:limit]:
        record = json.loads(line)
        state = env.step(Press(record["action"])).observation.state
        if free and first_press is None:
            first_press = record["action"]
        progress = env.get_progress()
        step = record["step"]
        assert all(progress.get(key) == value for key, value in record["progress"].items()), f"step {step}: the game left its recorded course"
        if state["context"] not in ("busy", "battle"):
            # while the map loads the id is new and the player is the old map's; the snapshot says busy then
            assert state["map"] == f"{progress['map'][0]}.{progress['map'][1]}", f"step {step}: map id"
            assert state["position"] == [progress["x"], progress["y"]], f"step {step}: {state['context']} snapshot with another map's player"
        if free and free["map"] != state["map"]:
            # the player left the map from the last tile it could act on, or the one ahead of it, which the snapshot listed as a door
            here, (dx, dy) = tuple(free["position"]), DELTA.get(first_press, (0, 0))
            doors = {tuple(place["position"]) for place in free["places"] if place["role"] == "door"}
            assert here in doors or (here[0] + dx, here[1] + dy) in doors, f"step {step}: left {free['map']} from {here} through no listed door"
            free = None
        if state["context"] == "overworld":
            free, first_press = state, None
        elif state["context"] == "dialogue":
            free = None  # a script may walk the player through a door
        if previous and previous["context"] == state["context"] == "dialogue":
            assert (previous["map"], previous["position"]) == (state["map"], state["position"]), f"step {step}: the player moved under a text box"
        previous = state
