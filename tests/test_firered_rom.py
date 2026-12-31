"""The same contract against real mGBA and a real FireRed ROM.

Skipped unless PORYGON_ROM and PORYGON_STATE point at local files. Neither
file is ever committed. PORYGON_STATE is a state written by `FireRedEnv.save`
with the player standing in the overworld.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import pytest

from environments.pokemon_firered import symbols as sym
from environments.pokemon_firered.text import decode
from environments.protocol import ObservationMode, Press

ROM = os.environ.get("PORYGON_ROM")
STATE = os.environ.get("PORYGON_STATE")
pytestmark = pytest.mark.skipif(not (ROM and STATE), reason="needs PORYGON_ROM and PORYGON_STATE")


@pytest.fixture
def env():
    from environments.pokemon_firered import FireRedConfig, FireRedEnv

    return FireRedEnv(FireRedConfig(Path(ROM), Path(STATE), ObservationMode.BOTH))


def test_reset_is_repeatable(env):
    first = env.reset()
    env.step(Press("A"))
    assert env.reset() == first


def test_observe_does_not_advance(env):
    env.reset()
    assert env.observe() == env.observe()


def test_symbols_read_plausible_values(env):
    state = env.reset().state
    assert 0x02000000 <= env._save_block1() < 0x02040000
    assert 0 <= len(state["party"]) <= 6
    for mon in state["party"]:
        assert 1 <= mon["level"] <= 100
        assert 0 <= mon["hp"] <= mon["max_hp"]


def test_step_changes_screen_or_state(env):
    before = env.reset()
    changed = False
    for key in ("UP", "DOWN", "LEFT", "RIGHT"):
        after = env.step(Press(key)).observation
        changed = changed or after.frame != before.frame or after.state != before.state
    assert changed


def test_progress_survives_save_and_reload(env, tmp_path):
    env.reset()
    env.step(Press("DOWN"))
    saved = env.get_progress()
    checkpoint = tmp_path / "after.state"
    env.save(checkpoint)
    env.reset()
    env.load(checkpoint)
    assert env.get_progress() == saved


def test_role_snapshot_at_the_bedroom_start(env):
    state = env.reset().state
    assert state["map"] == "4.1" and state["position"] == [6, 6] and state["facing"] == "UP"
    assert len(state["grid"]) == 9 and {len(row) for row in state["grid"]} == {12}
    assert state["grid"][5][6] == "#"  # the console above the start tile blocks the way up
    assert {"id": "door_0", "role": "door", "position": [10, 2], "leads_to": "4.0", "press": "LEFT"} in state["places"]


def test_harness_navigator_takes_the_stairs(env, tmp_path):
    import json

    from agents.harness import CrystalHarness
    from agents.models import ScriptedModel
    from evaluation.goals import Goal
    from evaluation.runner import Budgets, run

    plan = json.dumps({"why": "stairs", "tool": "go_to", "args": {"place": "door_0"}, "intention": "go downstairs"})
    result = run(run_dir=tmp_path / "run", env=env, player=CrystalHarness(ScriptedModel(lambda m: plan)), goal=Goal("down", "Go downstairs.", {"map": [4, 0]}), budgets=Budgets(max_steps=40))[0]
    assert result.success and result.model_calls == 1


def test_context_follows_dialogue_and_locked_input(env):
    assert env.reset().state["context"] == "overworld"
    state = env.step(Press("A")).observation.state  # the console above the start tile
    assert state["context"] == "dialogue"
    assert state["dialogue"] == {"text": "RED played with the NES.", "more": True}
    for _ in range(12):
        if env.step(Press("A")).observation.state["context"] == "overworld":
            break
    assert env.observe().state["context"] == "overworld"
    env.reset()
    env.step(Press("START"))
    assert env.observe().state["context"] == "busy"


BATTLE_STATE = os.environ.get("PORYGON_BATTLE_STATE")


@pytest.mark.skipif(not BATTLE_STATE, reason="needs PORYGON_BATTLE_STATE (a state inside a battle)")
def test_context_reports_battle_until_it_ends(env):
    env.load(Path(BATTLE_STATE))
    assert env.observe().state["context"] == "battle"
    for _ in range(400):
        if env.step(Press("A")).observation.state["context"] != "battle":
            break
    assert env.observe().state["context"] != "battle"


@pytest.mark.skipif(not BATTLE_STATE, reason="needs PORYGON_BATTLE_STATE (a state inside a battle)")
def test_battle_block_describes_the_rival_fight(env):
    env.load(Path(BATTLE_STATE))
    battle = env.observe().state["battle"]
    assert battle["active"] == {
        "species": 1, "name": "BULBASAUR", "level": 5, "hp": 20, "max_hp": 20,
        "hp_pct": 100.0, "status": [], "type_names": ["GRASS", "POISON"],
    }
    assert [(m["id"], m["kind"], m["power"], m["uses_left"], m["type"]) for m in battle["moves"]] == [
        ("tackle", "attack", 35, 35, 0),  # TYPE_NORMAL
        ("growl", "status", 0, 40, 0),
    ]
    assert all(m["effectiveness"] == 1.0 and m["hint"] == "neutral" for m in battle["moves"])  # the rival's starter is neutral to NORMAL
    opponent = battle["opponent"]
    assert (opponent["hp"], opponent["max_hp"], opponent["level"], opponent["catchable"]) == (18, 18, 5, False)
    assert opponent["hp_pct"] == 100.0 and opponent["status"] == [] and opponent["species"] and opponent["type_names"]
    assert any(o["id"] == "bag" and o["kind"] == "item" for o in battle["options"])


@pytest.mark.skipif(not BATTLE_STATE, reason="needs PORYGON_BATTLE_STATE (a state inside a battle)")
def test_harness_fights_the_rival_with_adapter_keys(env, tmp_path):
    from agents.harness import CrystalHarness
    from agents.models import ScriptedModel
    from environments.pokemon_firered import FireRedConfig, FireRedEnv
    from evaluation.goals import Goal
    from evaluation.runner import Budgets, run

    in_battle = FireRedEnv(FireRedConfig(Path(ROM), Path(BATTLE_STATE), ObservationMode.BOTH))
    model = ScriptedModel(lambda messages: '{"why": "damage", "option": "tackle"}')
    result = run(run_dir=tmp_path / "run", env=in_battle, player=CrystalHarness(model), goal=Goal("win", "Win the battle.", {"badge_count": 99}), budgets=Budgets(max_steps=400))[0]
    import json

    records = [json.loads(line) for line in (tmp_path / "run/trials/000/steps.jsonl").read_text().splitlines()]
    choices = [e["choice"] for r in records if r["kind"] == "decision" for e in r["decision"]["trace"]["events"] if e["type"] == "battle" and e.get("choice")]
    contexts = [r["observation"]["state"]["context"] for r in records if "observation" in r]
    assert choices and set(choices) == {"tackle"}
    assert "battle" in contexts and contexts[-1] != "battle"  # the fight ended


def test_door_kinds_say_which_doors_lead_outdoors():
    """Downstairs in the player's house: the front door leads outdoors, the stairs indoors."""
    from environments.pokemon_firered import FireRedConfig, FireRedEnv

    env = FireRedEnv(FireRedConfig(Path(ROM), Path(STATE), ObservationMode.STRUCTURED, door_kinds=True))
    assert env._map_kind(4, 0) == "indoors" and env._map_kind(3, 0) == "outdoors" and env._map_kind(3, 19) == "outdoors"
    state = env.reset().state
    assert all(place["leads_to_kind"] in ("outdoors", "indoors", "other") for place in state["places"] if place["role"] == "door")
    off = FireRedEnv(FireRedConfig(Path(ROM), Path(STATE), ObservationMode.STRUCTURED)).reset().state
    assert all("leads_to_kind" not in place for place in off["places"])


def test_progress_counts_the_party(env):
    assert env.reset() and env.get_progress()["party_count"] == len(env.observe().state["party"])


# States saved at milestones of a replayed trajectory (experiments/saves.md); gitignored like every state
MILESTONES = ("starter", "rival_beaten", "second_town", "parcel_delivered", "forest", "third_town", "gym_leader", "brock", "misty")


@pytest.mark.parametrize("name", MILESTONES)
def test_a_milestone_state_observes_the_same_on_every_load(env, name):
    from environments.pokemon_firered import FireRedConfig, FireRedEnv

    path = Path(__file__).resolve().parents[1] / "saves" / f"{name}.state"
    if not path.exists():
        pytest.skip(f"no {path}; experiments/saves.md says how it is made")
    env.load(path)
    first = env.observe()
    env.step(Press("A"))
    env.load(path)
    assert env.observe() == first  # screen, frame count and snapshot
    fresh = FireRedEnv(FireRedConfig(Path(ROM), Path(STATE), ObservationMode.BOTH))
    fresh.load(path)
    assert fresh.observe() == first


def _milestone_path(name: str) -> Path:
    path = Path(__file__).resolve().parents[1] / "saves" / f"{name}.state"
    if not path.exists():
        pytest.skip(f"no {path}; experiments/saves.md says how it is made")
    return path


def _menu_accepts_input(env) -> bool:
    """Whether a battle menu takes input now: some direction moves its cursor. Leaves the game where it was."""
    symbols, here = env._symbols, env._emulator.save_state()
    before = (env._read_u8(symbols.action_cursor), env._read_u8(symbols.move_cursor))
    moved = False
    for key in ("RIGHT", "LEFT", "UP", "DOWN"):
        env.step(Press(key))
        moved = moved or (env._read_u8(symbols.action_cursor), env._read_u8(symbols.move_cursor)) != before
        env._emulator.load_state(here)
    return moved


def _ball_count_on_screen(env) -> int:
    """Opens the bag from the overworld, turns to the Poké Balls pocket and reads the "×  5" the game prints for its one row."""
    for key in ["START", "DOWN", "DOWN", "A"] + ["WAIT"] * 3 + ["RIGHT", "WAIT", "WAIT"] * 2:
        env.step(Press(key))
    printed = env._emulator.read(env._symbols.string_var4, 5)
    assert printed[0] == 0xB9, "the game's × sign"
    return int(decode(printed[1:]))


@pytest.mark.parametrize("flip", [0, 5 ^ 1, 5 ^ 42])  # the five balls the save holds, then one and forty-two
@pytest.mark.parametrize("name", ["parcel_delivered", "brock"])  # two encryption keys
def test_bag_counts_are_the_ones_the_game_shows(env, name, flip):
    env.load(_milestone_path(name))
    stored = env._save_block1() + sym.SB1_BAG_POCKETS["poke_balls"][0] + 2
    _poke_u8(env, stored, env._read_u8(stored) ^ flip)
    shown = _ball_count_on_screen(env)
    inventory = env.observe().state["inventory"]
    assert shown == 5 ^ flip != env._read_u16(stored)
    assert [item["count"] for item in inventory["poke_balls"]] == [shown]
    assert all(item["count"] == 1 for item in inventory["key_items"] + inventory["tmhm"])


# From saves/forest.state to the first wild battle (steps 2848-2871 of the first-badge trajectory)
FOREST_TO_WILD_BATTLE = ["A", "WAIT", "UP", "UP", "UP", "RIGHT", "RIGHT", "UP", "UP", "RIGHT", "RIGHT", "UP", "UP", "UP", "UP"] + ["RIGHT"] * 7 + ["WAIT"] * 2


def _battle_states(env, approach, presses):
    """The snapshot after each press, from the end of `approach`, as (battle, menu accepts input) while in battle."""
    for key in approach:
        env.step(Press(key))
    seen = []
    for _ in range(presses):
        state = env.step(Press("A")).observation.state
        seen.append((state["context"], state.get("battle"), _menu_accepts_input(env) if state["context"] == "battle" else False))
    return seen


@pytest.mark.parametrize(("name", "approach"), [("gym_leader", ["A"] * 43), ("forest", FOREST_TO_WILD_BATTLE)])
def test_battle_options_are_filled_whenever_a_menu_accepts_input(env, name, approach):
    env.load(_milestone_path(name))
    seen = _battle_states(env, approach, 150)
    in_battle = [(battle, accepts) for context, battle, accepts in seen if context == "battle"]
    assert in_battle
    assert any(accepts for _, accepts in in_battle), "a menu should open within the run"
    assert [bool(battle["options"]) for battle, _ in in_battle] == [accepts for _, accepts in in_battle]


@pytest.mark.parametrize(("name", "approach"), [("gym_leader", ["A"] * 43), ("forest", FOREST_TO_WILD_BATTLE)])
def test_a_new_battle_never_shows_the_last_opponent(env, name, approach):
    """The opponent block holds the previous battle's Pokémon (at 0 hp) for a while after the battle starts."""
    env.load(_milestone_path(name))
    for key in approach:
        env.step(Press(key))
    contexts, opponents = [], []
    for _ in range(80):
        state = env.step(Press("A")).observation.state
        contexts.append(state["context"])
        if state["context"] == "battle":
            opponents.append(state["battle"]["opponent"])
    assert "battle" in contexts
    assert opponents[0]["hp"] == opponents[0]["max_hp"] > 0  # a fresh opponent, not the last one fainted
    if name == "gym_leader":
        assert opponents[0]["level"] == 12  # Brock's Geodude, not the 0 hp level 11 Pokémon from the battle before


def _open_the_action_menu(env, name="gym_leader", approach=("A",) * 43):
    env.load(_milestone_path(name))
    for key in approach:
        env.step(Press(key))
    for _ in range(300):
        state = env.step(Press("A")).observation.state
        if state["context"] == "battle" and state["battle"].get("menu") == "action":
            return state["battle"]
    raise AssertionError("the action menu never opened")


def _poke_u8(env, address, value):
    env._emulator._core.memory.u8[address] = value  # a test stands in for a move with no uses left


def test_the_snapshot_names_the_open_menu_and_its_cursor(env):
    battle = _open_the_action_menu(env)
    assert (battle["menu"], battle["cursor"], battle["input_ready"]) == ("action", 0, True)
    assert battle["message"] == "What will BULBASAUR do?"
    assert env.step(Press("RIGHT")).observation.state["battle"]["cursor"] == 1
    env.step(Press("LEFT"))
    battle = env.step(Press("A")).observation.state["battle"]
    assert (battle["menu"], battle["cursor"], battle["input_ready"], battle["message"]) == ("move", 0, True, "")
    assert env.step(Press("DOWN")).observation.state["battle"]["cursor"] == 2


def test_a_refused_move_shows_its_message_and_waits_for_a_confirm(env):
    _open_the_action_menu(env)
    _poke_u8(env, env._symbols.battle_mons + sym.BM_PP, 0)  # tackle: no uses left
    env.step(Press("A"))  # FIGHT
    before = env.observe().state["battle"]
    after = env.step(Press("A")).observation.state["battle"]  # tackle, which the game refuses
    assert before["menu"] == "move" and "menu" not in after
    assert not after["input_ready"]  # still printing: a press now would be lost
    while not after["input_ready"]:
        after = env.step(Press("WAIT")).observation.state["battle"]
    assert after["message"] == "There's no PP left for this move!" and after["input_ready"] and after["options"] == []
    assert env.step(Press("DOWN")).observation.state["battle"]["message"] == after["message"]  # a direction is ignored
    for _ in range(6):  # a confirm dismisses it, back to the move menu
        battle = env.step(Press("A")).observation.state["battle"]
        if battle.get("menu"):
            break
    assert battle["menu"] == "move"


def test_input_ready_is_false_while_a_move_plays_out(env):
    _open_the_action_menu(env)
    env.step(Press("A"))
    played = env.step(Press("A")).observation.state["battle"]  # tackle
    assert not played["input_ready"] and "menu" not in played and played["message"]


def test_a_battle_message_is_ready_only_while_the_game_waits_for_a_press(env, tmp_path):
    """A press at a ready message acts at once; a press while it still prints is lost (#86)."""
    env.load(_milestone_path("gym_leader"))
    ready_messages, locked_messages, saw_trainer_intro = 0, 0, False
    for _ in range(200):
        state = env.observe().state
        battle = state["battle"] if state["context"] == "battle" else None
        if battle and battle.get("menu") == "action":
            break
        if battle and not battle.get("menu") and battle["message"]:
            if battle["input_ready"]:
                ready_messages += 1
                saw_trainer_intro |= "would like to battle" in battle["message"]
                env.save(tmp_path / "branch.state")
                assert env.step(Press("A")).observation.state != state  # acts within the one step
                env.load(tmp_path / "branch.state")
            else:
                locked_messages += 1
        locked = state["context"] == "busy" or (battle is not None and not battle["input_ready"])
        env.step(Press("WAIT" if locked else "A"))
    else:
        raise AssertionError("a run of A when ready and WAIT when locked never reached the action menu")
    assert ready_messages and locked_messages and saw_trainer_intro


def test_oaks_tutorial_prompt_is_ready_and_only_a_press_moves_it_on(env):
    """Oak's comments in the first rival battle print in their own window (#123)."""
    path = _milestone_path("oak_tutorial")

    def printer():  # where the text has got to, and what the printer is doing
        at = env._symbols.text_printer + sym.OAK_PRINTER * sym.PRINTER_SIZE
        return env._read_u32(at), env._read_u8(at + sym.PRINTER_ACTIVE + 1)

    env.load(path)
    prompt = printer()
    assert env.observe().state["battle"]["input_ready"]
    for _ in range(8):
        assert env.step(Press("WAIT")).observation.state["battle"]["input_ready"] and printer() == prompt
    env.load(path)
    env.step(Press("A"))
    assert printer() != prompt


def _env_with(**config):
    from environments.pokemon_firered import FireRedConfig, FireRedEnv

    return FireRedEnv(FireRedConfig(Path(ROM), Path(STATE), ObservationMode.BOTH, **config))


def _press_while_a_move_plays_out(env, at_the_menu):
    env.load(at_the_menu)
    env.step(Press("A"))
    env.step(Press("A"))  # tackle: the turn plays out
    return env.step(Press("DOWN"))


@pytest.fixture
def at_the_action_menu(env, tmp_path):
    _open_the_action_menu(env)
    env.save(tmp_path / "menu.state")
    return tmp_path / "menu.state"


def test_waiting_for_input_is_off_by_default(at_the_action_menu):
    env = _env_with()
    result = _press_while_a_move_plays_out(env, at_the_action_menu)
    assert result.info == {} and result.frames_advanced == env.config.hold_frames + env.config.release_frames
    assert not result.observation.state["battle"]["input_ready"] or result.observation.state["battle"]["cursor"] != 2


def test_waiting_for_input_holds_a_press_until_the_menu_takes_it_and_counts_the_frames(at_the_action_menu):
    env = _env_with(wait_for_input=True)
    result = _press_while_a_move_plays_out(env, at_the_action_menu)
    waited = result.info["input_wait_frames"]
    assert waited > 0 and result.frames_advanced == waited + env.config.hold_frames + env.config.release_frames
    battle = result.observation.state["battle"]
    assert (battle["menu"], battle["cursor"]) == ("action", 2)  # the direction landed on the new turn's menu
    capped = _env_with(wait_for_input=True, max_input_wait_frames=5)
    assert _press_while_a_move_plays_out(capped, at_the_action_menu).info["input_wait_frames"] == 5


# The first 223 steps of the first-badge trajectory, from saves/start.state: down to the town, the rival's
# talk, the professor's escort to the lab. Steps 196-222 move the player with the text box gone.
def _press_runs(runs: str) -> list[str]:
    keys = []
    for run in runs.split():
        key, _, count = run.partition("x")
        keys += [key] * int(count or 1)
    return keys


ESCORT_TO_THE_LAB = _press_runs(
    "RIGHTx5 UPx5 WAIT RIGHT WAITx2 RIGHT WAITx3 LEFTx2 WAITx2 UPx2 WAITx2 DOWNx2 UPx3 WAITx2 LEFTx2 WAITx2 DOWNx5 LEFTx6 DOWNx4 WAITx2 "
    "DOWN WAIT LEFT DOWN WAITx2 LEFTx3 DOWNx2 WAITx2 RIGHTx2 UPx2 DOWNx3 WAITx4 RIGHTx7 DOWNx7 RIGHTx5 UPx2 WAITx3 UPx6 LEFTx2 UPx2 Ax5 B WAIT B WAIT "
    "DOWNx2 RIGHTx2 DOWNx7 WAITx3 DOWN WAITx6 DOWN LEFTx5 RIGHT UPx13 RIGHTx2 UPx3 WAITx2 A WAIT A WAIT A WAIT Ax48"
)


def test_the_context_is_dialogue_only_while_a_text_box_is_on_screen(env):
    """The game's script flags stay set through a cutscene that walks the player with no box up."""
    env.reset()
    moved_during_dialogue, seen, previous = [], set(), None
    for number, key in enumerate(ESCORT_TO_THE_LAB):
        state = env.step(Press(key)).observation.state
        seen.add(state["context"])
        if previous and previous["context"] == state["context"] == "dialogue" and (previous["map"], previous["position"]) != (state["map"], state["position"]):
            moved_during_dialogue.append(number)
        previous = state
    assert {"dialogue", "busy", "overworld"} <= seen
    assert moved_during_dialogue == []


def test_the_dialogue_is_the_screen_the_box_shows_and_says_when_more_follows(env):
    env.reset()
    shown = []
    for _ in range(12):
        state = env.step(Press("A")).observation.state  # the console above the start tile
        if state["context"] != "dialogue":
            break
        if not shown or state["dialogue"] != shown[-1]:
            shown.append(state["dialogue"])
    assert shown == [{"text": "RED played with the NES.", "more": True}, {"text": "…Okay! It's time to go!", "more": False}]


def test_a_box_that_is_closed_is_no_dialogue(env):
    env.reset()
    for _ in range(12):
        state = env.step(Press("A")).observation.state
        if state["context"] != "dialogue":
            break
    assert state["context"] == "overworld" and "dialogue" not in state


def test_a_warp_never_pairs_a_map_id_with_another_maps_player(env):
    """Walking out of the house and into the lab: the map id changes some frames before the player and objects do."""
    env.reset()
    maps = set()
    for number, key in enumerate(ESCORT_TO_THE_LAB[:110]):
        state = env.step(Press(key)).observation.state
        progress = env.get_progress()
        maps.add(state["map"])
        if state["context"] == "busy":
            continue
        assert state["map"] == f"{progress['map'][0]}.{progress['map'][1]}", f"step {number}"
        assert state["position"] == [progress["x"], progress["y"]], f"step {number}: {state['context']} snapshot with {state['map']} and another map's player"
    assert {"4.1", "4.0", "3.0", "4.3"} <= maps  # bedroom, house, town, lab


def _stand_on(env, x: int, y: int) -> None:
    """Put the player on tile (x, y) of the current map, as if it had walked there and stopped."""
    memory, symbols, block = env._emulator._core.memory, env._symbols, env._save_block1()
    for offset, value in ((0, x), (2, y)):
        memory.u8[block + offset], memory.u8[block + offset + 1] = value & 255, value >> 8
    for index in range(sym.OBJECT_EVENT_COUNT):
        base = symbols.object_events + index * sym.OBJECT_EVENT_SIZE
        if env._read_u32(base) & 1 and env._read_u8(base + sym.OBJ_LOCAL_ID) == sym.PLAYER_LOCAL_ID:
            for offset in (sym.OBJ_COORDS, sym.OBJ_COORDS + 4):  # current and previous tile
                memory.u8[base + offset], memory.u8[base + offset + 1] = (x + sym.MAP_OFFSET) & 255, (x + sym.MAP_OFFSET) >> 8
                memory.u8[base + offset + 2], memory.u8[base + offset + 3] = (y + sym.MAP_OFFSET) & 255, (y + sym.MAP_OFFSET) >> 8
    env.step(Press("WAIT"))


def _doors(env):
    return {tuple(place["position"]): place for place in env.observe().state["places"] if place["role"] == "door"}


def _map_after(env, key, presses=4):
    for _ in range(presses):
        env.step(Press(key))
    return env.observe().state["map"]


def test_only_warp_tiles_are_doors_and_stairs_say_which_key_fires_them(env):
    """In the player's house three events lead to town but only the one on a door tile fires."""
    env.reset()
    assert _doors(env) == {(10, 2): {"id": "door_0", "role": "door", "position": [10, 2], "leads_to": "4.0", "press": "LEFT"}}
    for key in ("UP", "DOWN", "RIGHT"):  # the stairs warp only to the west, into the wall
        _stand_on(env, 10, 2)
        assert _map_after(env, key) == "4.1"
    _stand_on(env, 10, 2)
    assert _map_after(env, "LEFT") == "4.0"
    house = _doors(env)
    assert set(house) == {(4, 8), (10, 2)}  # (5, 8) and (3, 9) are warp events on plain tiles
    assert house[(4, 8)]["press"] == "DOWN" and house[(10, 2)]["press"] == "RIGHT"
    snapshot = env._emulator.save_state()
    for (x, y), door in house.items():
        _stand_on(env, x, y)
        assert _map_after(env, door["press"]) == door["leads_to"]
        env._emulator.load_state(snapshot)
    for dead in ((5, 8), (3, 9)):  # the events the old snapshot listed as doors do nothing
        _stand_on(env, *dead)
        assert _map_after(env, "DOWN") == "4.0"
        env._emulator.load_state(snapshot)


def _ids(state, role):
    return {place["id"]: tuple(place["position"]) for place in state["places"] if place["role"] == role}


def test_objects_far_from_the_camera_are_listed_from_the_map_header(env):
    """The lab's balls, PokéDexes and rival stand there from the start; the game loads them as the player comes near."""
    env.reset()
    for key in ESCORT_TO_THE_LAB[:102]:
        state = env.step(Press(key)).observation.state
    assert state["map"] == "4.3" and state["position"][1] >= 11  # just inside the door, the table far north
    assert _ids(state, "item") == {"item_5": (8, 4), "item_6": (9, 4), "item_7": (10, 4)}
    assert _ids(state, "object") == {"object_9": (4, 1), "object_10": (5, 1)}  # the PokéDexes on the table
    assert {"person_1", "person_2", "person_3", "person_8"} <= set(_ids(state, "person"))  # the people loaded near the door and the rival at the table
    assert "person_4" not in _ids(state, "person")  # the professor's removal flag is set: he is out
    for x, y in [*_ids(state, "item").values(), *_ids(state, "object").values()]:
        assert state["grid"][y][x] == "#"


def test_item_notes_say_what_an_item_looks_like():
    """The note names the sprite, only on items, and only when the switch is on."""
    from environments.pokemon_firered import FireRedConfig, FireRedEnv

    places = {}
    for item_notes in (False, True):
        env = FireRedEnv(FireRedConfig(Path(ROM), Path(STATE), ObservationMode.STRUCTURED, item_notes=item_notes))
        env.reset()
        for key in ESCORT_TO_THE_LAB[:102]:
            state = env.step(Press(key)).observation.state
        places[item_notes] = state["places"]
    assert all("note" not in place for place in places[False])
    assert [place for place in places[True] if "note" in place] == [{**place, "note": "looks like a ball"} for place in places[False] if place["role"] == "item"]
    assert len(places[True]) == len(places[False]) and any("note" in place for place in places[True])


def test_the_navigator_takes_a_ball_off_the_lab_table(env):
    """An item on a table cannot be stood on: go_to stops beside it, and talk_to there picks the starter."""
    from agents.harness.tools import tool_steps

    def run(tool, observation):
        steps = tool_steps(tool, {"place": "item_5"}, observation, KEYS, {"A", "B", "UP", "DOWN", "LEFT", "RIGHT", "WAIT"})
        action = next(steps)
        try:
            while True:
                observation = env.step(action).observation
                action = steps.send(observation)
        except StopIteration as done:
            return done.value, observation

    env.reset()
    for key in ESCORT_TO_THE_LAB:
        observation = env.step(Press(key)).observation
    for _ in range(80):  # the rest of the professor's speech, until the player has control
        if observation.state["context"] == "overworld":
            break
        observation = env.step(Press("A" if observation.state["context"] == "dialogue" else "WAIT")).observation
    assert observation.state["map"] == "4.3" and observation.state["context"] == "overworld"

    result, observation = run("go_to", observation)
    assert result == "standing next to [8, 4], facing it"
    result, observation = run("talk_to", observation)
    assert result.endswith("started a conversation") and "BULBASAUR" in observation.state["dialogue"]["text"]
    for _ in range(40):
        env.step(Press("A"))
        if env.get_progress()["party_count"] == 1:
            break
    assert env.get_progress()["party_count"] == 1


KEYS = {"up": "UP", "down": "DOWN", "left": "LEFT", "right": "RIGHT", "confirm": "A", "wait": "WAIT"}


def test_script_triggers_show_as_trigger_tiles_while_armed(env):
    env.load(_milestone_path("second_town"))
    state = env.observe().state
    assert set(_ids(state, "trigger").values()) == {(22, 11), (36, 11)}  # the guard's road north, and the east exit
    assert state["grid"][11][22] == "."  # a walkable tile: the trigger is why it is no open road
    # the guard's trigger is armed while variable 0x4051 is 0; the errand sets it to 1
    block = env._save_block1() + sym.SB1_VARS + (0x4051 - sym.FIRST_VAR) * 2
    env._emulator._core.memory.u8[block] = 1
    assert set(_ids(env.observe().state, "trigger").values()) == {(20, 8), (22, 8), (36, 11)}


def test_people_and_obstacles_have_their_own_roles(env):
    env.load(_milestone_path("second_town"))
    state = env.observe().state
    assert {"object_2", "object_8"} <= set(_ids(state, "object"))  # cut trees, far to the north
    assert {"person_1", "person_3", "person_4", "person_5", "person_6", "person_7"} == set(_ids(state, "person"))


NICKNAME_PROMPT = _press_runs(
    "Ax32 DOWNx2 RIGHTx3 UP A WAIT A WAIT Bx3 WAITx7 Ax30 Bx6 DOWNx4 RIGHTx3 UPx2 A WAITx8 A WAITx6 A WAITx6 A WAIT A WAIT A WAIT A WAIT A WAIT A WAIT "
    "A WAIT A WAIT A WAIT A WAIT A WAIT A WAIT A WAIT A WAITx3 START WAIT"
)


def test_a_yes_no_prompt_is_a_menu_with_its_choices_and_cursor(env):
    env.reset()
    for key in [*ESCORT_TO_THE_LAB, *NICKNAME_PROMPT]:
        state = env.step(Press(key)).observation.state
    assert state["context"] == "menu" and "dialogue" not in state
    assert state["menu"] == {"name": "yes_no", "prompt": "Do you want to give a nickname to this BULBASAUR?", "options": ["YES", "NO"], "cursor": 0, "exit": 1}
    assert env.step(Press("DOWN")).observation.state["menu"]["cursor"] == 1
    assert env.step(Press("UP")).observation.state["menu"]["cursor"] == 0
    env.step(Press("A"))  # YES: the naming screen
    for _ in range(4):
        state = env.step(Press("WAIT")).observation.state
    assert (state["context"], state["screen"]) == ("busy", "naming screen")


def test_the_start_menu_and_the_screens_it_opens_are_named_while_busy(env):
    env.load(_milestone_path("rival_beaten"))
    assert env.observe().state["context"] == "overworld"
    state = env.step(Press("START")).observation.state
    assert (state["context"], state["screen"]) == ("busy", "start menu")
    env.step(Press("A"))  # POKéMON
    for _ in range(6):
        state = env.step(Press("WAIT")).observation.state
    assert (state["context"], state["screen"]) == ("busy", "party screen")
    for _ in range(8):  # back out: the party screen, then the Start menu
        state = env.step(Press("B")).observation.state
    assert state["context"] == "overworld" and "screen" not in state


def _open_the_shop_menu(env):
    env.load(_milestone_path("mart_clerk"))
    for _ in range(10):
        state = env.step(Press("A")).observation.state
        if state["context"] == "menu":
            return state
    raise AssertionError("the shop menu never opened")


def test_the_mart_menu_is_a_menu_whose_exit_is_see_ya(env):
    """The clerk's BUY / SELL / SEE YA! box read as dialogue, so A kept buying (the Viridian shop loop)."""
    state = _open_the_shop_menu(env)
    assert "dialogue" not in state
    assert state["menu"] == {"name": "shop", "prompt": "Hi, there! May I help you?", "options": ["BUY", "SELL", "SEE YA!"], "cursor": 0, "exit": 2}
    assert env.step(Press("DOWN")).observation.state["menu"]["cursor"] == 1
    assert env.step(Press("DOWN")).observation.state["menu"]["cursor"] == 2
    texts = [env.step(Press(key)).observation.state.get("dialogue", {}).get("text") for key in ["A"] + ["WAIT"] * 6]
    assert "Please come again!" in texts


def test_buy_on_the_mart_menu_opens_the_buy_list(env):
    _open_the_shop_menu(env)
    screens = [env.step(Press(key)).observation.state.get("screen") for key in ["A"] + ["WAIT"] * 6]
    assert "shop buy list" in screens


def test_events_read_the_parcel_errand_from_the_game():
    """FLAG_SYS_POKEDEX_GET is set by the lab script that takes the parcel; get_progress() doesn't change then."""
    from environments.pokemon_firered import FireRedConfig, FireRedEnv

    env = FireRedEnv(FireRedConfig(Path(ROM), Path(STATE), ObservationMode.STRUCTURED))
    expected = {"starter": False, "rival_beaten": False, "second_town": False, "parcel_delivered": True, "forest": True}
    for name, delivered in expected.items():
        env.load(_milestone_path(name))
        assert env.observe().state["events"] == {"got_starter": True, "parcel_delivered": delivered, "got_ss_ticket": False, "got_hm_cut": False}, name


def test_the_parcel_milestone_holds_from_the_delivery_on():
    """The ladder's `firered-deliver-parcel` reads `events` from get_progress(), so a logged trial can score it."""
    from environments.pokemon_firered import FireRedConfig, FireRedEnv
    from evaluation.ladder import Ladder

    parcel = next(m for m in Ladder.load(Path("experiments/ladders/firered.json")).milestones if m.task_id == "firered-deliver-parcel")
    env = FireRedEnv(FireRedConfig(Path(ROM), Path(STATE), ObservationMode.STRUCTURED))
    expected = {"starter": False, "rival_beaten": False, "second_town": False, "parcel_delivered": True, "forest": True}
    for name, delivered in expected.items():
        env.load(_milestone_path(name))
        assert parcel.is_met(env.get_progress()) is delivered, name


def test_the_third_badge_chain_starts_unmet_and_follows_the_games_flags(env):
    from evaluation.goals import goal_from_dict

    env.load(_milestone_path("misty"))
    levels = goal_from_dict(json.loads(Path("experiments/opus/firered_opus_chain_badge3_crystal_harness.json").read_text())["goal"]).levels
    assert env.ram_state()["badges"] == 0b11 and env.get_progress()["badges"][1] is True
    flags = env._save_block1() + sym.SB1_FLAGS
    for level, flag in zip(levels, (sym.FLAG_GOT_SS_TICKET, sym.FLAG_GOT_HM01, sym.FLAG_BADGE01_GET + 2), strict=True):
        assert not level.goal.is_met(env.get_progress()), level.goal.task_id
        address = flags + flag // 8
        _poke_u8(env, address, env._read_u8(address) | 1 << flag % 8)
        assert level.goal.is_met(env.get_progress()), level.goal.task_id


@pytest.mark.parametrize(("item", "flag"), [(265, sym.FLAG_GOT_SS_TICKET), (339, sym.FLAG_GOT_HM01)])
def test_the_script_that_gives_the_item_sets_the_flag_the_level_reads(env, item, flag):
    """In the ROM's event scripts: `setorcopyvar VAR_0x8000, item` (a giveitem's first command), then `setflag flag`."""
    scripts = env._emulator.read(0x08160000, 0x20000)
    gives = scripts.index(b"\x1a\x00\x80" + item.to_bytes(2, "little"))
    assert b"\x29" + flag.to_bytes(2, "little") in scripts[gives:gives + 32]


def _open_the_word_editor(env):
    """`easy_chat.state` is one `A` from the profile editor (trial 1 of opus-chain3-viridian-fix, step 2990)."""
    env.load(_milestone_path("easy_chat"))
    assert env.observe().state["context"] == "dialogue"
    state = env.step(Press("A")).observation.state
    for _ in range(8):
        if state["context"] == "menu":
            return state
        state = env.step(Press("WAIT")).observation.state
    raise AssertionError("the word editor never showed as a menu")


def test_the_word_editor_is_a_menu_whose_exit_is_b_up_a(env):
    """The editor read as busy, so the harness only waited (the Easy Chat stall); its quit is B, then UP to YES, then A."""
    state = _open_the_word_editor(env)
    assert state["menu"] == {"name": "easy_chat", "prompt": "The word editor (a phrase-writing screen)", "options": ["QUIT"], "cursor": 0, "exit": 0, "exit_keys": ["B", "UP", "A"]}
    state = env.step(Press("B")).observation.state
    for _ in range(3):
        state = env.step(Press("WAIT")).observation.state
    assert state["menu"] == {"name": "easy_chat_quit", "prompt": "Quit the word editor?", "options": ["YES", "NO"], "cursor": 1, "exit": 0}
    assert env.step(Press("UP")).observation.state["menu"]["cursor"] == 0
    state = env.step(Press("B")).observation.state
    for _ in range(3):
        state = env.step(Press("WAIT")).observation.state
    assert state["menu"]["name"] == "easy_chat", "the yes/no bytes outlive the prompt; the editor must not read as still asking"
    env.step(Press("B"))
    for _ in range(3):
        env.step(Press("WAIT"))
    env.step(Press("UP"))
    env.step(Press("A"))
    for _ in range(12):
        state = env.step(Press("WAIT")).observation.state
    assert state["context"] != "menu" and "menu" not in state and state["map"] == "6.5"


def test_the_word_editor_exit_presses_leave_it_in_three_taps(env):
    _open_the_word_editor(env)
    for key in ("B", "UP", "A"):
        state = env.step(Press(key)).observation.state
    for _ in range(12):
        state = env.step(Press("WAIT")).observation.state
    assert "menu" not in state


def test_the_word_editor_is_not_a_quit_prompt_on_a_stale_yes_no_byte(env):
    """With the yes/no bytes left at (cursor, 0, 1) by an earlier prompt, the editor with no prompt of its own is still `easy_chat`."""
    _open_the_word_editor(env)
    cursor = env._symbols.yes_no_cursor
    for offset, value in enumerate((1, 0, 1)):
        env._emulator._core.memory.u8[cursor + offset] = value
    assert env._emulator.read(cursor, 3) == bytes([1, 0, 1])
    assert env.observe().state["menu"]["name"] == "easy_chat"


# The two battle stalls of the second-badge Opus run, from saves of that run (experiments/saves.md)


def _harness_plays(env, answer, *, until, limit):
    """The Crystal harness on the ROM with `answer(system, user)` as its model; returns the trace events and the questions asked."""
    from agents.harness import CrystalHarness
    from agents.models import ScriptedModel

    asked, events = [], []

    def reply(messages):
        asked.append(messages[0].content)
        return json.dumps(answer(messages[0].content, messages[-1].content))

    harness = CrystalHarness(ScriptedModel(reply))
    harness.start_trial("win")
    for _ in range(limit):
        observation = env.observe()
        if until(observation.state):
            return events, asked
        decision = harness.decide(observation, env.legal_actions())
        events += decision.trace["events"]
        env.step(decision.action)
    raise AssertionError(f"not there after {limit} presses")


def _party_move_ids(env):
    from environments.pokemon_firered import ram_state

    return [move for move, _ in ram_state.party_moves(env._emulator, env._symbols, 0)]


@pytest.mark.parametrize(
    ("choice", "moves"),
    [("tackle", [77, 45, 73, 22]), ("growl", [33, 77, 73, 22]), ("vine whip", [33, 45, 73, 77]), ("skip", [33, 45, 73, 22])],
)
def test_the_move_the_model_names_is_the_one_forgotten(env, choice, moves):
    """Poisonpowder (77) for Tackle (33), Growl (45), Leech Seed (73) or Vine Whip (22); then Sleep Powder asks the same."""
    env.load(_milestone_path("learn_move"))
    learn = env.observe().state["battle"]["learn_move"]
    assert [o["id"] for o in learn["options"]] == ["tackle", "growl", "leech seed", "vine whip", "skip"] and learn["new"]["id"] == "poisonpowder"
    next_prompt = lambda state: state["battle"].get("learn_move", {}).get("new", {}).get("id") == "sleep powder"
    events, asked = _harness_plays(env, lambda system, user: {"why": "", "option": choice}, until=next_prompt, limit=80)
    assert _party_move_ids(env) == moves and len(asked) == 1
    assert [e["choice"] for e in events if e["type"] == "learn_move"] == [choice]


def test_the_move_list_takes_a_press_exactly_when_its_options_are_listed(env, tmp_path):
    env.load(_milestone_path("learn_move"))
    env.step(Press("A"))
    listed = 0
    for _ in range(8):
        battle = env.observe().state["battle"]
        env.save(tmp_path / "branch.state")
        before = env._read_u8(env._symbols.move_list_cursor)
        env.step(Press("DOWN"))
        moved = env._read_u8(env._symbols.move_list_cursor) != before
        env.load(tmp_path / "branch.state")
        assert bool(battle["learn_move"]["options"]) == battle["input_ready"] == moved
        listed += moved
        env.step(Press("WAIT"))
    assert 0 < listed < 8


# The same prompt from a TM and from an evolution. No run has met either yet, so these set them up in memory: the
# leader's TM becomes one the starter can learn, and the starter becomes a species that evolves after this battle.

TOXIC, TOXIC_TM, SLEEP_POWDER, METAPOD, METAPOD_LEVEL_15_EXP = 92, 294, 79, 11, 3400


def _turn_into(env, species, exp):
    """Make the first party member another species, encrypted and checksummed the way the game stores it."""
    import struct

    from environments.pokemon_firered.ram_state import decrypt_pokemon_block

    base = env._symbols.player_party
    raw = env._emulator.read(base, sym.MON_SIZE)
    block = bytearray(decrypt_pokemon_block(raw))
    personality, trainer = struct.unpack_from("<II", raw, sym.MON_PERSONALITY)
    struct.pack_into("<H2xI", block, 12 * sym.SUBSTRUCT_ORDERS[personality % 24].index(sym.SUBSTRUCT_GROWTH), species, exp)
    words = [word ^ personality ^ trainer for word in struct.unpack("<12I", block)]
    for at, data in ((0x1C, struct.pack("<H", sum(struct.unpack("<24H", block)) & 0xFFFF)), (sym.MON_ENCRYPTED, struct.pack("<12I", *words))):
        for offset, value in enumerate(data):
            _poke_u8(env, base + at + offset, value)


def _use_the_tm(env):
    env.load(_milestone_path("brock"))
    for offset, value in enumerate(TOXIC_TM.to_bytes(2, "little")):
        _poke_u8(env, env._save_block1() + sym.SB1_BAG_POCKETS["tmhm"][0] + offset, value)
    # Start, BAG, the key items, TM CASE, OPEN, the TM, USE, the starter
    for key, waits in (("START", 2), ("DOWN", 1), ("DOWN", 1), ("A", 6), ("RIGHT", 4), ("DOWN", 1), ("A", 2), ("A", 12), ("A", 4), ("A", 6), ("A", 0)):
        env.step(Press(key))
        for _ in range(waits):
            env.step(Press("WAIT"))
    return "toxic"


def _evolve_after_a_battle(env):
    env.load(_milestone_path("learn_move"))
    sleep_powder = lambda state: (state["battle"].get("learn_move") or {"new": {}})["new"].get("id") == "sleep powder"
    skip = lambda system, user: {"why": "", "option": "skip"}
    _harness_plays(env, skip, until=sleep_powder, limit=80)
    _harness_plays(env, skip, until=lambda state: "learn_move" not in state["battle"], limit=80)
    _turn_into(env, METAPOD, METAPOD_LEVEL_15_EXP)
    _harness_plays(env, skip, until=lambda state: "learn_move" in state["battle"], limit=200)
    return "sleep powder"


def _prompt(state):
    return state.get("learn_move") or (state.get("battle") or {}).get("learn_move")


@pytest.mark.parametrize(("bring_up", "move"), [(_use_the_tm, TOXIC), (_evolve_after_a_battle, SLEEP_POWDER)])
@pytest.mark.parametrize(("choice", "slot"), [("tackle", 0), ("vine whip", 3), ("skip", None)])
def test_a_tm_or_an_evolution_asks_the_model_which_move_to_forget(env, bring_up, move, choice, slot):
    name = bring_up(env)
    learn = _prompt(env.observe().state)
    assert learn["new"]["id"] == name
    moves = [33, 45, 73, 22]
    assert _party_move_ids(env) == moves
    events, asked = _harness_plays(env, lambda system, user: {"why": "", "option": choice}, until=lambda state: not _prompt(state), limit=80)
    for _ in range(80):  # the rest is text: "1, 2, and... Poof!"
        env.step(Press("B"))
    if slot is not None:
        moves[slot] = move
    assert _party_move_ids(env) == moves and len(asked) == 1
    assert [(e["new"], e["choice"]) for e in events if e["type"] == "learn_move"] == [(name, choice)]


@pytest.mark.parametrize("bring_up", [_use_the_tm, _evolve_after_a_battle])
def test_its_boxes_and_list_take_a_press_exactly_when_their_options_are_listed(env, tmp_path, bring_up):
    """DOWN moves a cursor when `options` has a walk to an answer, and at no other time, until the list is up."""
    bring_up(env)
    cursors = lambda: [env._read_u8(at) for at in (env._symbols.yes_no_cursor, env._symbols.battle_yes_no_cursor, env._symbols.move_list_cursor)]
    seen = []
    for _ in range(60):
        options = _prompt(env.observe().state)["options"]
        walk = any(len(option["keys"]) > 1 for option in options)
        env.save(tmp_path / "branch.state")
        before = cursors()
        env.step(Press("DOWN"))
        moved = cursors() != before
        env.load(tmp_path / "branch.state")
        assert moved == walk
        rows = len({tuple(option["keys"]) for option in options})
        seen.append(rows)
        if rows == 5:
            break
        env.step(Press("A" if options else "WAIT"))
    assert seen[-1] == 5 and 2 in seen and 0 in seen, "the yes/no box, a wait, and the list"


def test_the_party_menu_and_the_summary_screen_are_not_the_prompt(env):
    env.load(_milestone_path("brock"))
    for key, waits in (("START", 2), ("DOWN", 1), ("A", 6), ("A", 2), ("A", 8), ("B", 6), ("B", 6)):
        env.step(Press(key))
        for _ in range(waits + 1):
            assert _prompt(env.observe().state) is None
            env.step(Press("WAIT"))


def test_a_fight_with_no_damaging_move_left_is_won_with_struggle(env):
    """The Metapod the run was stuck on. Its moves are cut to one or two uses, so the fallback comes soon."""
    env.load(_milestone_path("no_attack"))
    battle = env.observe().state["battle"]
    assert battle["opponent"]["name"] == "METAPOD" and [m["uses_left"] for m in battle["moves"]] == [15, 40, 0, 0]
    _poke_u8(env, env._symbols.battle_mons + sym.BM_PP, 1)
    _poke_u8(env, env._symbols.battle_mons + sym.BM_PP + 1, 2)

    def answer(system, user):
        if system.startswith("You are the planner"):
            return {"why": "use them up", "tool": "battle_option", "args": {"option": "growl"}, "intention": "win"}
        return {"why": "", "option": "bag"}

    events, asked = _harness_plays(env, answer, until=lambda state: state["context"] == "overworld", limit=600)
    assert len(asked) == 1, "the planner's one choice"
    choices = [e["choice"] for e in events if e["type"] == "battle"]
    assert choices[:2] == ["growl", "sleep powder"] and set(choices[2:]) == {"struggle"}
    assert env.observe().state["map"] == "3.21"  # won where it stood, not sent back to a healing center


# Switching. Every save has a party of one, so these write more members into memory before the battle starts.


def _add_member(env, slot, species, moves, hp, max_hp=30, *, layout=None):
    """A copy of the starter in `slot` as another Pokémon: its own personality, species, moves and HP, encrypted as the game stores it.

    `layout` (personality % 24) is the order its data is stored in.
    """
    from environments.pokemon_firered.ram_state import decrypt_pokemon_block

    party = env._symbols.player_party
    raw = bytearray(env._emulator.read(party, sym.MON_SIZE))
    personality, trainer = struct.unpack_from("<II", raw, sym.MON_PERSONALITY)
    block, order = decrypt_pokemon_block(bytes(raw)), sym.SUBSTRUCT_ORDERS[personality % 24]
    parts = [bytearray(block[12 * order.index(kind) : 12 * order.index(kind) + 12]) for kind in range(4)]
    struct.pack_into("<H", parts[sym.SUBSTRUCT_GROWTH], sym.GROWTH_SPECIES, species)
    struct.pack_into("<4H4B", parts[sym.SUBSTRUCT_ATTACKS], 0, *(moves + [0] * 4)[:4], *([20] * len(moves) + [0] * 4)[:4])
    personality += slot if layout is None else 24 + layout - personality % 24
    block = b"".join(bytes(parts[kind]) for kind in sym.SUBSTRUCT_ORDERS[personality % 24])
    struct.pack_into("<I", raw, sym.MON_PERSONALITY, personality)
    struct.pack_into("<H", raw, 0x1C, sum(struct.unpack("<24H", block)) & 0xFFFF)  # the checksum; a wrong one makes it a Bad Egg
    for word, value in enumerate(struct.unpack("<12I", block)):
        struct.pack_into("<I", raw, sym.MON_ENCRYPTED + 4 * word, value ^ personality ^ trainer)
    struct.pack_into("<HH", raw, sym.MON_HP, hp, max_hp)
    _poke(env, party + slot * sym.MON_SIZE, bytes(raw))
    _poke_u8(env, env._symbols.player_party_count, slot + 1)


def _poke(env, address, data):
    for offset, value in enumerate(data):
        _poke_u8(env, address + offset, value)


def _battler_hp(env, battler, hp):
    _poke(env, env._symbols.battle_mons + battler * sym.BATTLER_SIZE + sym.BM_HP, struct.pack("<H", hp))


PIDGEY, RATTATA, MEOWTH = (16, [33, 16]), (19, [33]), (52, [10, 45])  # species, moves


def _leader_fight(env):
    """The first gym leader's battle at its first menu: the starter out, then Pidgey, a fainted Rattata, Meowth, a second Pidgey."""
    env.load(_milestone_path("gym_leader"))
    for slot, ((species, moves), hp) in enumerate([(PIDGEY, 30), (RATTATA, 0), (MEOWTH, 30), (PIDGEY, 25)], start=1):
        _add_member(env, slot, species, moves, hp)
    for _ in range(80):
        if (env.observe().state.get("battle") or {}).get("menu") == "action":
            return
        env.step(Press("A"))
    raise AssertionError("no battle menu")


def _out(env):
    return env.observe().state["battle"]["active"]["name"]


def _at_menu(name):
    return lambda state: state["context"] == "battle" and state["battle"].get("menu") == "action" and state["battle"]["active"]["name"] == name


def _choices(events):
    return [e["choice"] for e in events if e["type"] == "battle"]


def test_the_model_switches_to_the_member_it_names_whatever_order_the_screen_shows(env):
    _leader_fight(env)
    _battler_hp(env, 1, 200)  # the opponent outlasts the test
    for name, choice in [("PIDGEY", "switch to pidgey"), ("MEOWTH", "switch to meowth"), ("BULBASAUR", "switch to bulbasaur"), ("PIDGEY", "switch to pidgey 2"), ("MEOWTH", "switch to meowth")]:
        offered = [o["id"] for o in env.observe().state["battle"]["options"] if o["kind"] == "switch"]
        assert choice in offered and not any("rattata" in option for option in offered), "a fainted member is not offered"
        events, asked = _harness_plays(env, lambda system, user: {"why": "", "option": choice}, until=_at_menu(name), limit=80)
        assert _choices(events) == [choice] and len(asked) == 1
        slot = env._read_u16(env._symbols.battler_party_indexes)
        assert slot == {"switch to pidgey": 1, "switch to meowth": 3, "switch to bulbasaur": 0, "switch to pidgey 2": 4}[choice]


@pytest.mark.parametrize("layout", range(24))
def test_a_members_moves_are_read_as_the_game_reads_them_in_every_data_layout(env, layout):
    env.load(_milestone_path("gym_leader"))
    _add_member(env, 1, *PIDGEY, 30, layout=layout)
    for _ in range(80):
        if (env.observe().state.get("battle") or {}).get("menu") == "action":
            break
        env.step(Press("A"))
    option = next(o for o in env.observe().state["battle"]["options"] if o["kind"] == "switch")
    assert option["name"] == "PIDGEY" and [m["id"] for m in option["moves"]] == ["tackle", "gust"]
    _harness_plays(env, lambda system, user: {"why": "", "option": "switch to pidgey"}, until=lambda state: state["battle"]["active"]["name"] == "PIDGEY", limit=40)
    assert [m["id"] for m in env.observe().state["battle"]["moves"]] == ["tackle", "gust"]


def test_after_a_faint_in_a_trainer_battle_the_model_says_who_goes_in(env):
    """Blind confirms pick the fainted one for ever here: "has no energy left to battle!"."""
    _leader_fight(env)
    _battler_hp(env, 1, 200)

    def answer(system, user):
        return {"why": "", "option": "tackle" if "'id': 'bag'" in user else "switch to meowth"}

    _battler_hp(env, 0, 1)
    events, asked = _harness_plays(env, answer, until=_at_menu("MEOWTH"), limit=300)
    last = [e for e in events if e["type"] == "battle"][-1]
    assert last["choice"] == "switch to meowth" and last["allowed"] == ["switch to pidgey", "switch to meowth", "switch to pidgey 2"]
    assert not [e for e in events if e["type"] == "handler_cycle"]


@pytest.mark.parametrize(("choice", "out"), [("stay", "BULBASAUR"), ("switch to meowth", "MEOWTH")])
def test_the_model_answers_whether_to_change_before_the_trainers_next_one(env, choice, out):
    _leader_fight(env)
    _battler_hp(env, 1, 1)
    asked_to_change = []

    def answer(system, user):
        if "'stay'" in user:
            asked_to_change.append(user)
            return {"why": "", "option": choice}
        return {"why": "", "option": "tackle"}

    until = lambda state: bool(asked_to_change) and _at_menu(out)(state)
    events, _ = _harness_plays(env, answer, until=until, limit=300)
    assert len(asked_to_change) == 1 and "is about to use ONIX" in asked_to_change[0] and "effectiveness" not in asked_to_change[0]
    assert env.observe().state["battle"]["opponent"]["name"] == "ONIX" and choice in _choices(events)


@pytest.mark.parametrize("choice", ["switch to pidgey", "run"])
def test_after_a_faint_in_a_wild_battle_the_model_sends_another_or_runs(env, choice):
    env.load(_milestone_path("forest"))
    _add_member(env, 1, *PIDGEY, 30)
    for key in FOREST_TO_WILD_BATTLE:
        env.step(Press(key))
    asked_next = []

    def answer(system, user):
        if "Use next" in user:
            asked_next.append(user)
            return {"why": "", "option": choice}
        return {"why": "", "option": "growl"}

    def until(state):
        if state["context"] == "battle" and not asked_next and state["battle"]["active"]["hp"]:
            _battler_hp(env, 0, 1)
        if choice == "run":
            return bool(asked_next) and state["context"] == "overworld"
        return bool(asked_next) and _at_menu("PIDGEY")(state)

    _harness_plays(env, answer, until=until, limit=400)
    assert len(asked_next) == 1
    assert env.observe().state["map"] == "1.0"  # still in the forest, not sent back to a healing center


HELD = {  # what is written over our battler (0) or the opponent (1), and what the party screen is then opened for
    "nothing": ([], sym.PARTY_CHOOSE),
    "wrapped": ([(0, sym.BM_STATUS2, "<I", 0x2000)], sym.PARTY_CANT_SWITCH),
    "mean look": ([(0, sym.BM_STATUS2, "<I", 0x04000000)], sym.PARTY_CANT_SWITCH),
    "shadow tag": ([(1, sym.BM_ABILITY, "<B", 23)], sym.PARTY_ABILITY_HOLDS),
    "arena trap": ([(1, sym.BM_ABILITY, "<B", 71)], sym.PARTY_ABILITY_HOLDS),
    "arena trap, we fly": ([(1, sym.BM_ABILITY, "<B", 71), (0, sym.BM_TYPE2, "<B", 2)], sym.PARTY_CHOOSE),
    "arena trap, we levitate": ([(1, sym.BM_ABILITY, "<B", 71), (0, sym.BM_ABILITY, "<B", 26)], sym.PARTY_CHOOSE),
    "magnet pull": ([(1, sym.BM_ABILITY, "<B", 42)], sym.PARTY_CHOOSE),
    "magnet pull, we are steel": ([(1, sym.BM_ABILITY, "<B", 42), (0, sym.BM_TYPE2, "<B", 8)], sym.PARTY_ABILITY_HOLDS),
}


def test_a_switch_is_offered_exactly_when_the_game_allows_one(env, tmp_path):
    _leader_fight(env)
    env.save(tmp_path / "menu.state")
    for what, (writes, opened_for) in HELD.items():
        env.load(tmp_path / "menu.state")
        for battler, offset, form, value in writes:
            _poke(env, env._symbols.battle_mons + battler * sym.BATTLER_SIZE + offset, struct.pack(form, value))
        offered = any(o["kind"] == "switch" for o in env.observe().state["battle"]["options"])
        for key in ("DOWN", "A", "WAIT", "WAIT", "WAIT", "WAIT"):
            env.step(Press(key))
        battle = env.observe().state["battle"]
        assert battle["menu"] == "party" and env._read_u8(env._symbols.party_menu_action) == opened_for, what
        assert offered == (opened_for == sym.PARTY_CHOOSE) == any(o["kind"] == "switch" for o in battle["options"]), what
        assert battle["options"][0]["id"] == "stay", what


def test_the_party_screen_lists_its_options_exactly_while_it_takes_a_press(env, tmp_path):
    _leader_fight(env)
    for key in ("DOWN", "A"):
        env.step(Press(key))
    listed = 0
    for _ in range(8):
        battle = env.observe().state["battle"]
        env.save(tmp_path / "branch.state")
        before = env._read_u8(env._symbols.party_menu_slot)
        env.step(Press("DOWN"))
        moved = env._read_u8(env._symbols.party_menu_slot) != before
        env.load(tmp_path / "branch.state")
        assert bool(battle["options"]) == battle["input_ready"] == moved
        listed += moved
        env.step(Press("WAIT"))
    assert 0 < listed < 8


@pytest.mark.parametrize("presses", [["DOWN"] * row for row in range(6)] + [["UP"]])
def test_the_keys_reach_a_member_from_any_row_of_the_party_screen(env, presses):
    """Rows 0 to 4 are the party and the next is CANCEL, which UP from the first row wraps to."""
    _leader_fight(env)
    for key in ["DOWN", "A"] + ["WAIT"] * 4 + presses:
        env.step(Press(key))
    option = next(o for o in env.observe().state["battle"]["options"] if o["id"] == "switch to meowth")
    for key in option["keys"]:
        env.step(Press(key))
    battle = env.observe().state["battle"]
    assert battle["menu"] == "party member" and env._read_u8(env._symbols.party_menu_slot) == 3
    keys = {o["id"]: o["keys"] for o in battle["options"]}
    assert keys["switch to meowth"] == ["A"] and keys["switch to pidgey"] == keys["stay"] == ["B"]


def test_progress_reads_the_hidden_scoreboards_fields():
    """What the full-game configs score on, over the milestone states: none is a champion, and levels and the Pokédex only grow."""
    from environments.pokemon_firered import FireRedConfig, FireRedEnv

    env = FireRedEnv(FireRedConfig(Path(ROM), Path(STATE), ObservationMode.STRUCTURED, events=False))
    assert "events" not in env.reset().state
    expected = {"starter": ([5], 1), "second_town": ([7], 4), "parcel_delivered": ([7], 4), "third_town": ([11], 8), "gym_leader": ([12], 10)}
    for name, (levels, seen) in expected.items():
        env.load(_milestone_path(name))
        progress = env.get_progress()
        assert (progress["party_levels"], progress["pokedex_seen"], progress["pokedex_caught"]) == (levels, seen, 1), name
        delivered = name not in ("starter", "second_town")
        assert progress["events"] == {
            "got_starter": True, "parcel_delivered": delivered, "got_ss_ticket": False, "got_hm_cut": False, "parcel_fetched": delivered, "elite_four_beaten": False, "champion": False,
        }, name
