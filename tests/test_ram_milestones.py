"""Offline unit tests for the RAM-state extractor, the ordered milestone grader, and the split CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.protocol import Decision, Review
from environments.pokemon_firered import FireRedConfig, FireRedEnv
from environments.pokemon_firered import ram_state, symbols as sym
from environments.pokemon_firered.emulator import Emulator
from environments.protocol import ObservationMode, Press
from environments.pokemon_firered.milestones import MT_MOON_MAPS
from evaluation.ram_milestones import OrderedMilestoneGrader, StallDetector
from experiments.ram_milestones import FIRERED_MILESTONES, main, render_markdown, run_split, write_comparison
from tests.fake_gba import FakeGBA

SYMBOLS = sym.TABLES[("BPRE", 0)]


def make_env(tmp_path: Path, fake: FakeGBA | None = None):
    fake = fake or FakeGBA(Path("unused.gba"))
    state = tmp_path / "saves" / "start.state"
    env = FireRedEnv(FireRedConfig(rom_path=Path("unused.gba"), initial_state=state, mode=ObservationMode.STRUCTURED), make_emulator=lambda _: fake)
    env.save(state)
    return env, fake


def snap(badges=0, party=1, starter=False, pokedex=False, map=(3, 0)):
    return {
        "map": list(map),
        "x": 5,
        "y": 7,
        "badges": badges,
        "party": [{"species": 1}] * party,
        "key_items": [],
        "events": {"got_starter": starter, "got_pokedex": pokedex},
    }


# Extractor


def test_extract_reads_map_position_and_badges(tmp_path):
    env, fake = make_env(tmp_path)
    fake.set_map(6, 2)
    fake.set_position(6, 4)
    fake.set_badge(0)
    fake.set_badge(2)
    state = ram_state.extract(fake, SYMBOLS)
    assert (state.map_group, state.map_num, state.x, state.y) == (6, 2, 6, 4)
    assert state.badges == 0b101
    assert state.to_dict()["badge_count"] == 2


def test_extract_reads_named_event_flags(tmp_path):
    _, fake = make_env(tmp_path)
    assert ram_state.extract(fake, SYMBOLS).events == {"got_starter": False, "got_pokedex": False}
    fake.set_flag(sym.FLAG_SYS_POKEMON_GET)
    fake.set_flag(sym.FLAG_SYS_POKEDEX_GET)
    assert ram_state.extract(fake, SYMBOLS).events == {"got_starter": True, "got_pokedex": True}


@pytest.mark.parametrize("personality", [0, 5, 13, 23, 0xDEADBEEF])
def test_extract_decrypts_party_species_hp_and_moves(tmp_path, personality):
    _, fake = make_env(tmp_path)
    fake.give_mon(0, species=25, moves=(33, 45, 0, 82), level=12, hp=7, max_hp=31, personality=personality, ot_id=0x12345678)
    fake.give_mon(1, species=150, moves=(10,), personality=personality ^ 7, ot_id=99)
    mon0, mon1 = ram_state.extract(fake, SYMBOLS).party
    assert (mon0.species, mon0.moves, mon0.level, mon0.hp, mon0.max_hp) == (25, (33, 45, 82), 12, 7, 31)
    assert (mon1.species, mon1.moves) == (150, (10,))


def test_extract_reads_key_items_and_drops_empty_slots(tmp_path):
    _, fake = make_env(tmp_path)
    fake.set_key_items([0x17, 0x1A, 0, 0x2C])
    assert ram_state.extract(fake, SYMBOLS).key_items == (0x17, 0x1A, 0x2C)


def test_extract_is_deterministic_across_a_save_state_round_trip(tmp_path):
    env, fake = make_env(tmp_path)
    fake.give_mon(0, species=4, moves=(33,), personality=9, ot_id=1)
    fake.set_badge(1)
    fake.set_key_items([5])
    first = ram_state.extract(fake, SYMBOLS)
    blob = fake.save_state()
    fake.set_badge(0)
    fake.set_position(0, 0)
    fake.load_state(blob)
    assert ram_state.extract(fake, SYMBOLS) == first
    assert env.ram_state() == first.to_dict()


# Ordered milestone grader


def test_grader_advances_only_in_order():
    grader = OrderedMilestoneGrader(FIRERED_MILESTONES)
    report = grader.observe(snap(starter=True))
    assert report.reached == 1 and report.first_unmet == "oaks_parcel"
    # Brock's badge before the parcel does not count: the chain is ordered
    report = grader.observe(snap(starter=True, badges=0b001))
    assert report.reached == 1
    # parcel and Brock (still set) clear together at one snapshot
    report = grader.observe(snap(starter=True, pokedex=True, badges=0b001))
    assert report.reached == 3 and report.met["brock"]
    report = grader.observe(snap(starter=True, pokedex=True, badges=0b001, map=(1, 2)))
    assert report.reached == 4 and report.first_unmet == "misty"
    report = grader.observe(snap(starter=True, pokedex=True, badges=0b111))
    assert report.reached == 6 and report.first_unmet is None
    assert set(report.met_at) == {m.name for m in FIRERED_MILESTONES}


def test_grader_needs_a_starter_before_anything_else():
    grader = OrderedMilestoneGrader(FIRERED_MILESTONES)
    report = grader.observe(snap(party=0, starter=False, pokedex=True, badges=0b111))
    assert report.reached == 0 and report.first_unmet == "starter"


def test_mt_moon_milestone_covers_all_three_floors():
    assert MT_MOON_MAPS == {(1, 1), (1, 2), (1, 3)}
    grader = OrderedMilestoneGrader(FIRERED_MILESTONES)
    for step in range(3):
        grader.observe(snap(starter=True, pokedex=True, badges=0b001))
    for floor in (1, 2, 3):
        grader = OrderedMilestoneGrader(FIRERED_MILESTONES)
        for _ in range(3):
            grader.observe(snap(starter=True, pokedex=True, badges=0b001))
        assert grader.observe(snap(starter=True, pokedex=True, badges=0b001, map=(1, floor))).reached == 4


# Stall detection


def test_stall_detector_fires_on_repeated_tiles_only():
    stall = StallDetector(window=5, min_distinct=2)
    for _ in range(4):
        assert not stall.observe(3, 0, 5, 7)
    assert stall.observe(3, 0, 5, 7)  # fifth sample, one distinct tile
    assert stall.stalled and stall.stall_step == 4
    stall.observe(3, 0, 6, 7)  # two distinct tiles in the window: still within the threshold
    assert stall.stalled
    assert not stall.observe(3, 0, 7, 7)  # three distinct tiles clear it
    assert not stall.stalled


def test_stall_detector_ignores_a_short_window():
    stall = StallDetector(window=10, min_distinct=1)
    for _ in range(9):
        assert not stall.observe(3, 0, 5, 7)
    assert stall.observe(3, 0, 5, 7)


# Split runner


class ScriptedPlayer:
    """A stand-in harness: plays a fixed key forever."""

    def __init__(self, name: str, key: str) -> None:
        self.name = name
        self.key = key

    def mechanisms(self):
        return {}

    def start_trial(self, goal: str) -> None:
        pass

    def decide(self, observation, legal_actions):
        return Decision(Press(self.key), None, ())

    def end_trial(self, outcome):
        return Review()


def test_run_split_grades_milestones_and_movement(tmp_path):
    env, fake = make_env(tmp_path)
    fake.set_flag(sym.FLAG_SYS_POKEMON_GET)
    result = run_split(env, ScriptedPlayer("walker", "RIGHT"), harness="walker", split="start", max_steps=25)
    assert result.steps == 25 and result.frames > 0
    assert result.met["starter"] and result.reached == 1  # nothing else is reachable from the start state
    assert not result.stalled  # the walker covers a new tile every step
    assert result.final_state["x"] > 5


def test_run_split_detects_a_repeated_tile_stall(tmp_path):
    env, _ = make_env(tmp_path)
    result = run_split(env, ScriptedPlayer("staller", "WAIT"), harness="staller", split="start", max_steps=25, stall_window=20)
    assert result.stalled and result.stall_step == 19
    assert result.reached == 1  # the default fake party already counts as the starter


# Comparison outputs


def test_comparison_table_json_and_markdown(tmp_path):
    env, fake = make_env(tmp_path)
    fake.set_flag(sym.FLAG_SYS_POKEMON_GET)
    rows = [
        run_split(env, ScriptedPlayer("walker", "RIGHT"), harness="walker", split="a", max_steps=25).to_dict(),
        run_split(env, ScriptedPlayer("staller", "WAIT"), harness="staller", split="b", max_steps=25).to_dict(),
    ]
    names = [m.name for m in FIRERED_MILESTONES]
    json_path, md_path = write_comparison(tmp_path / "out", rows, names)
    data = json.loads(json_path.read_text())
    assert data["milestones"] == names and len(data["rows"]) == 2
    md = md_path.read_text()
    assert render_markdown(rows, names) == md
    assert "| harness | split |" in md and "✓" in md
    assert "walker | a" in md and "staller | b" in md


def test_main_runs_harnesses_over_splits_and_writes_both_outputs(tmp_path):
    env, fake = make_env(tmp_path)
    state = tmp_path / "saves" / "start.state"
    out = tmp_path / "out"
    code = main(
        [
            "--rom", "unused.gba",
            "--splits", f"start={state}",
            "--harness", "walker",
            "--harness", "staller",
            "--model", "fake",
            "--steps", "25",
            "--out", str(out),
        ],
        make_emulator=lambda _rom: FakeGBA(Path("unused.gba")),
        make_player=lambda name: ScriptedPlayer(name, "RIGHT" if name == "walker" else "WAIT"),
    )
    assert code == 0
    data = json.loads((out / "comparison.json").read_text())
    assert [(r["harness"], r["split"]) for r in data["rows"]] == [("walker", "start"), ("staller", "start")]
    walker, staller = data["rows"]
    assert walker["reached"] == 1 and not walker["stalled"]
    assert staller["stalled"] and staller["stall_step"] == 19
    assert "surge" in (out / "comparison.md").read_text()
