"""Battle-state decoding from FireRed RAM and the deterministic battle/item helpers.

The decoder is driven by a fake memory (a dict of address -> byte) for the pure
unit tests, and by FakeGBA for the adapter integration. The helpers in
agents/battle.py are tested over plain snapshot dicts, the way a harness sees them.
"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from agents import battle as battle_decisions
from environments.pokemon_firered import symbols as sym
from environments.pokemon_firered.battle_state import (
    BattleDecoder,
    decode_status,
    effectiveness,
    effectiveness_hint,
    item_name,
    species_name,
    type_name,
)
from environments.pokemon_firered.text import decode
from environments.protocol import ObservationMode
from tests.fake_gba import BAG_KEY, FakeGBA, SAVE_BLOCK1

# Gen III constants used to lay out fake RAM: species, types, moves, items.
SQUIRTLE, CHARMANDER, BULBASAUR = 7, 4, 1
TYPE_NORMAL, TYPE_FIRE, TYPE_WATER, TYPE_GRASS, TYPE_ELECTRIC, TYPE_GROUND, TYPE_GHOST, TYPE_ROCK = 0, 10, 11, 12, 13, 4, 7, 5
TACKLE, GROWL, WATER_GUN, EMBER = 33, 45, 55, 52
POKE_BALL, POTION, PARLYZ_HEAL = 4, 13, 18


def encode_name(name: str) -> bytes:
    """A ROM move/species name in the game's charmap: uppercase letters then 0xFF, padded to 13."""
    return bytes([0xBB + ord(c) - 65 for c in name]) + b"\xff" + b"\x00" * (sym.MOVE_NAME_SIZE - len(name) - 1)


class FakeMemory:
    """A sparse byte memory behind the `read(address, size)` the decoder takes; unwritten bytes read as 0."""

    def __init__(self) -> None:
        self.cells: dict[int, int] = {}

    def poke(self, address: int, data: bytes) -> None:
        for offset, byte in enumerate(data):
            self.cells[address + offset] = byte

    def read(self, address: int, size: int) -> bytes:
        return bytes(self.cells.get(address + offset, 0) for offset in range(size))


@pytest.fixture
def memory() -> FakeMemory:
    return FakeMemory()


@pytest.fixture
def symbols():
    return sym.TABLES[("BPRE", 0)]


def poke_move(mem: FakeMemory, symbols, move_id: int, name: str, power: int, move_type: int) -> None:
    record = symbols.battle_moves + move_id * sym.MOVE_SIZE
    mem.poke(record + sym.MOVE_POWER, bytes([power]))
    mem.poke(record + sym.MOVE_TYPE, bytes([move_type]))
    mem.poke(symbols.move_names + move_id * sym.MOVE_NAME_SIZE, encode_name(name))


def poke_battler(mem: FakeMemory, symbols, index: int, *, species: int, level: int, hp: int, max_hp: int,
                 type1: int, type2: int | None = None, status1: int = 0, moves: list[tuple[int, int]] = ()) -> None:
    """Write one gBattleMons block; `moves` is a list of (move id, pp)."""
    base = symbols.battle_mons + index * sym.BATTLER_SIZE
    mem.poke(base + sym.BM_SPECIES, struct.pack("<H", species))
    for slot, (move_id, pp) in enumerate(moves):
        mem.poke(base + sym.BM_MOVES + slot * 2, struct.pack("<H", move_id))
        mem.poke(base + sym.BM_PP + slot, bytes([pp]))
    mem.poke(base + sym.BM_TYPE1, bytes([type1]))
    mem.poke(base + sym.BM_TYPE2, bytes([type2 if type2 is not None else type1]))
    mem.poke(base + sym.BM_HP, struct.pack("<H", hp))
    mem.poke(base + sym.BM_LEVEL, bytes([level]))
    mem.poke(base + sym.BM_MAX_HP, struct.pack("<H", max_hp))
    mem.poke(base + sym.BM_STATUS1, struct.pack("<I", status1))


# Type chart and hints


@pytest.mark.parametrize(
    ("move_type", "defender", "expected"),
    [
        (TYPE_WATER, [TYPE_FIRE], 2.0),
        (TYPE_FIRE, [TYPE_GRASS], 2.0),
        (TYPE_ELECTRIC, [TYPE_GROUND], 0.0),
        (TYPE_ELECTRIC, [TYPE_WATER, TYPE_FIRE], 2.0),  # dual type: super effective against both halves
        (TYPE_FIRE, [TYPE_GRASS, TYPE_ROCK], 1.0),  # 2 x 0.5 stacks back to neutral
        (TYPE_ELECTRIC, [11, 2], 4.0),  # water/flying: 2 x 2
        (TYPE_NORMAL, [TYPE_GHOST], 0.0),
        (TYPE_WATER, [TYPE_WATER], 0.5),
        (TYPE_NORMAL, [TYPE_FIRE], 1.0),
    ],
)
def test_effectiveness_uses_the_gen_iii_chart(move_type, defender, expected):
    assert effectiveness(move_type, defender) == expected


def test_effectiveness_hints_name_the_matchup():
    assert effectiveness_hint(0.0) == "immune"
    assert effectiveness_hint(2.0) == "super_effective"
    assert effectiveness_hint(4.0) == "super_effective"
    assert effectiveness_hint(0.5) == "not_very_effective"
    assert effectiveness_hint(1.0) == "neutral"


# Status word


def test_decode_status_reads_the_major_conditions():
    assert decode_status(0) == []
    assert decode_status(0b101) == ["sleep"]  # bits 0-2 hold the remaining turns
    assert decode_status(sym.STATUS1_PARALYSIS) == ["paralysis"]
    assert decode_status(sym.STATUS1_BURN) == ["burn"]
    assert decode_status(sym.STATUS1_FREEZE) == ["freeze"]
    assert decode_status(sym.STATUS1_POISON) == ["poison"]
    assert decode_status(sym.STATUS1_TOXIC | sym.STATUS1_POISON) == ["badly_poisoned"]
    assert decode_status(sym.STATUS1_POISON | sym.STATUS1_PARALYSIS) == ["poison", "paralysis"]


# Name tables


def test_name_tables_cover_the_kanto_dex_and_fall_back():
    assert species_name(1) == "BULBASAUR" and species_name(151) == "MEW" and species_name(25) == "PIKACHU"
    assert species_name(0) == "?" and species_name(412) == "#412"
    assert item_name(POKE_BALL) == "poke_ball" and item_name(POTION) == "potion"
    assert item_name(999) == "item_999"
    assert type_name(TYPE_WATER) == "WATER" and type_name(99) == "type_99"
    assert decode(encode_name("TACKLE")) == "TACKLE"


# The decoder over fake RAM


def test_decoder_reads_a_full_battler(memory, symbols):
    poke_move(memory, symbols, TACKLE, "TACKLE", 35, TYPE_NORMAL)
    poke_move(memory, symbols, WATER_GUN, "WATERGUN", 40, TYPE_WATER)
    poke_battler(
        memory, symbols, 0, species=SQUIRTLE, level=12, hp=9, max_hp=30,
        type1=TYPE_WATER, status1=sym.STATUS1_PARALYSIS, moves=[(WATER_GUN, 20), (TACKLE, 0)],
    )
    battler = BattleDecoder(memory.read, symbols).battler(0)
    assert battler["species"] == SQUIRTLE and battler["name"] == "SQUIRTLE"
    assert (battler["level"], battler["hp"], battler["max_hp"], battler["hp_pct"]) == (12, 9, 30, 30.0)
    assert battler["status"] == ["paralysis"]
    assert battler["types"] == [TYPE_WATER] and battler["type_names"] == ["WATER"]
    assert [(m["id"], m["power"], m["type"], m["pp"]) for m in battler["moves"]] == [
        ("watergun", 40, TYPE_WATER, 20),
        ("tackle", 35, TYPE_NORMAL, 0),
    ]


def test_decoder_reports_dual_types_and_annotates_moves_against_the_opponent(memory, symbols):
    poke_move(memory, symbols, WATER_GUN, "WATERGUN", 40, TYPE_WATER)
    poke_move(memory, symbols, TACKLE, "TACKLE", 35, TYPE_NORMAL)
    poke_battler(memory, symbols, 0, species=SQUIRTLE, level=5, hp=20, max_hp=20, type1=TYPE_WATER, moves=[(WATER_GUN, 15), (TACKLE, 35)])
    poke_battler(memory, symbols, 1, species=CHARMANDER, level=5, hp=18, max_hp=18, type1=TYPE_FIRE)
    battle = BattleDecoder(memory.read, symbols).battle()
    assert battle["opponent"]["type_names"] == ["FIRE"]
    water_gun, tackle = battle["active"]["moves"]
    assert (water_gun["effectiveness"], water_gun["hint"]) == (2.0, "super_effective")
    assert (tackle["effectiveness"], tackle["hint"]) == (1.0, "neutral")


def test_decoder_reads_the_bag_pockets(memory, symbols):
    block, block2, key = 0x02025000, 0x02024000, 0x59EB915E
    memory.poke(block2 + sym.SB2_ENCRYPTION_KEY, struct.pack("<I", key))
    memory.poke(block + 0x0310, struct.pack("<HH", POTION, 3 ^ 0x915E))  # items pocket, slot 0
    memory.poke(block + 0x0310 + 4, struct.pack("<HH", 0, 0x915E))  # empty slot: skipped
    memory.poke(block + 0x0430, struct.pack("<HH", POKE_BALL, 5 ^ 0x915E))  # poke_balls pocket, slot 0
    pockets = BattleDecoder(memory.read, symbols).inventory(block, block2)
    assert pockets["items"] == [{"id": POTION, "name": "potion", "role": "heal_hp", "strength": 20, "count": 3}]
    assert pockets["poke_balls"] == [{"id": POKE_BALL, "name": "poke_ball", "role": "catch", "strength": 9, "count": 5}]
    assert pockets["key_items"] == [] and pockets["berries"] == []


# The adapter end to end over FakeGBA


SYMBOLS = sym.TABLES[("BPRE", 0)]


def make_battle_env(tmp_path: Path, *, trainer: bool = False) -> tuple:
    from environments.pokemon_firered import FireRedConfig, FireRedEnv

    fake = FakeGBA(Path("unused.gba"))
    # ROM tables: tackle (normal), water gun (water), growl (normal status)
    for move_id, name, power, move_type in ((TACKLE, "TACKLE", 35, TYPE_NORMAL), (WATER_GUN, "WATERGUN", 40, TYPE_WATER), (GROWL, "GROWL", 0, TYPE_NORMAL)):
        fake.poke(SYMBOLS.battle_moves + move_id * sym.MOVE_SIZE + sym.MOVE_POWER, bytes([power]))
        fake.poke(SYMBOLS.battle_moves + move_id * sym.MOVE_SIZE + sym.MOVE_TYPE, bytes([move_type]))
        fake.poke(SYMBOLS.move_names + move_id * sym.MOVE_NAME_SIZE, encode_name(name))
    # gBattleMons: our Squirtle with Water Gun and Tackle, the opponent's Charmander
    ours = SYMBOLS.battle_mons
    fake.poke(ours + sym.BM_SPECIES, struct.pack("<H", SQUIRTLE))
    fake.poke(ours + sym.BM_MOVES, struct.pack("<HHHH", WATER_GUN, TACKLE, 0, 0))
    fake.poke(ours + sym.BM_PP, bytes([15, 35, 0, 0]))
    fake.poke(ours + sym.BM_TYPE1, bytes([TYPE_WATER]))
    fake.poke(ours + sym.BM_TYPE2, bytes([TYPE_WATER]))
    fake.poke(ours + sym.BM_HP, struct.pack("<H", 20))
    fake.poke(ours + sym.BM_LEVEL, bytes([5]))
    fake.poke(ours + sym.BM_MAX_HP, struct.pack("<H", 20))
    foe = SYMBOLS.battle_mons + sym.BATTLER_SIZE
    fake.poke(foe + sym.BM_SPECIES, struct.pack("<H", CHARMANDER))
    fake.poke(foe + sym.BM_TYPE1, bytes([TYPE_FIRE]))
    fake.poke(foe + sym.BM_TYPE2, bytes([TYPE_FIRE]))
    fake.poke(foe + sym.BM_HP, struct.pack("<H", 9))
    fake.poke(foe + sym.BM_LEVEL, bytes([5]))
    fake.poke(foe + sym.BM_MAX_HP, struct.pack("<H", 18))
    fake.poke(foe + sym.BM_STATUS1, struct.pack("<I", sym.STATUS1_BURN))
    # the battle is live and waiting on the action menu
    flags = fake.read(SYMBOLS.main_flags, 1)[0]
    fake.poke(SYMBOLS.main_flags, bytes([flags | sym.IN_BATTLE_BIT]))
    fake.poke(SYMBOLS.battle_main_func, struct.pack("<I", 0x0801333D))  # past battle_data_loading
    fake.poke(SYMBOLS.controller_func, struct.pack("<I", next(iter(SYMBOLS.choose_action))))
    fake.poke(SYMBOLS.battle_type_flags, struct.pack("<I", sym.BATTLE_TYPE_TRAINER if trainer else 0))
    fake.poke(SYMBOLS.action_cursor, bytes([0]))
    fake.poke(SYMBOLS.move_cursor, bytes([0]))
    # the bag: a potion and a Poké Ball
    fake.poke(SAVE_BLOCK1 + 0x0310, struct.pack("<HH", POTION, 2 ^ BAG_KEY & 0xFFFF))
    fake.poke(SAVE_BLOCK1 + 0x0430, struct.pack("<HH", POKE_BALL, 5 ^ BAG_KEY & 0xFFFF))

    state = tmp_path / "saves" / "battle.state"
    config = FireRedConfig(rom_path=Path("unused.gba"), initial_state=state, mode=ObservationMode.STRUCTURED)
    env = FireRedEnv(config, make_emulator=lambda _: fake)
    env.save(state)
    env.reset()
    return env, fake


def test_adapter_battle_block_is_fully_decoded(tmp_path):
    env, _ = make_battle_env(tmp_path)
    battle = env.observe().state["battle"]
    assert env.observe().state["context"] == "battle"
    assert battle["active"]["name"] == "SQUIRTLE" and battle["active"]["species"] == SQUIRTLE
    assert battle["active"]["type_names"] == ["WATER"] and battle["active"]["hp_pct"] == 100.0
    assert battle["opponent"]["name"] == "CHARMANDER" and battle["opponent"]["type_names"] == ["FIRE"]
    assert battle["opponent"]["hp_pct"] == 50.0 and battle["opponent"]["status"] == ["burn"]
    assert battle["opponent"]["catchable"] is True
    water_gun, tackle = battle["moves"]
    assert water_gun["id"] == "watergun" and water_gun["uses_left"] == 15
    assert (water_gun["type"], water_gun["effectiveness"], water_gun["hint"]) == (TYPE_WATER, 2.0, "super_effective")
    assert (tackle["effectiveness"], tackle["hint"]) == (1.0, "neutral")


def test_adapter_battle_options_include_moves_bag_and_run(tmp_path):
    env, _ = make_battle_env(tmp_path)
    options = env.observe().state["battle"]["options"]
    assert [o["id"] for o in options] == ["watergun", "tackle", "bag", "run"]
    assert options[2] == {"id": "bag", "kind": "item", "keys": ["RIGHT", "A"]}
    assert options[0]["keys"] == ["A", "A"]  # cursor on FIGHT, move cursor on slot 0
    assert options[1]["keys"] == ["A", "RIGHT", "A"]  # tackle is move slot 1 (top-right of the 2x2 grid)


def test_trainer_battles_offer_no_run_and_no_catch(tmp_path):
    env, _ = make_battle_env(tmp_path, trainer=True)
    battle = env.observe().state["battle"]
    assert [o["id"] for o in battle["options"]] == ["watergun", "tackle", "bag"]
    assert battle["opponent"]["catchable"] is False


def test_struggle_is_offered_once_no_move_has_uses_left(tmp_path):
    env, fake = make_battle_env(tmp_path, trainer=True)
    fake.poke(SYMBOLS.battle_mons + sym.BM_PP, bytes([0, 1, 0, 0]))
    assert [o["id"] for o in env.observe().state["battle"]["options"]] == ["watergun", "tackle", "bag"]
    fake.poke(SYMBOLS.battle_mons + sym.BM_PP, bytes([0, 0, 0, 0]))
    fake.poke(SYMBOLS.action_cursor, bytes([sym.ACTION_BAG]))
    options = env.observe().state["battle"]["options"]
    assert [o["id"] for o in options] == ["watergun", "tackle", "struggle", "bag"]
    assert options[2] == {"id": "struggle", "kind": "fallback", "power": 50, "keys": ["LEFT", "A"]}  # back onto FIGHT


# The prompt to forget a move for a new one


BATTLE_STRUCT = 0x02031000
CUT = 15


def ask_to_learn(fake, *, at, box_open, cursor=0):
    """Squirtle, second in the party, wants to learn Ember; the fighter in battle is someone else."""
    fake.give_mon(0, CHARMANDER, (GROWL,), pp=(7,))
    fake.give_mon(1, SQUIRTLE, (TACKLE, CUT, WATER_GUN), personality=7, ot_id=99, pp=(12, 30, 0))
    poke_move(fake, SYMBOLS, EMBER, "EMBER", 40, TYPE_FIRE)
    poke_move(fake, SYMBOLS, CUT, "CUT", 50, TYPE_NORMAL)
    fake.poke(SYMBOLS.battle_moves + EMBER * sym.MOVE_SIZE + sym.MOVE_PP, bytes([25]))
    fake.poke(SYMBOLS.controller_func, struct.pack("<I", 0))  # no menu of the fight is open
    fake.poke(SYMBOLS.battle_struct, struct.pack("<I", BATTLE_STRUCT))
    fake.poke(BATTLE_STRUCT + sym.BATTLE_STRUCT_EXP_GETTER, bytes([1]))
    fake.poke(SYMBOLS.move_to_learn, struct.pack("<H", EMBER))
    fake.poke(SYMBOLS.battle_script, struct.pack("<I", at))
    fake.poke(SYMBOLS.learn_move_state, bytes([sym.LEARN_MOVE_BOX_OPEN if box_open else 3]))
    fake.poke(SYMBOLS.battle_yes_no_cursor, bytes([cursor]))


def keys_by_option(battle):
    return {option["id"]: option["keys"] for option in battle["learn_move"]["options"]}


def test_the_learn_move_prompt_names_the_learners_moves_and_the_way_to_each_answer(tmp_path):
    env, fake = make_battle_env(tmp_path)
    assert "learn_move" not in env.observe().state["battle"]
    ask_to_learn(fake, at=SYMBOLS.learn_move_ask, box_open=True)
    battle = env.observe().state["battle"]
    assert battle["learn_move"]["new"] == {"id": "ember", "power": 40, "type_name": "FIRE", "uses": 25}
    assert battle["learn_move"]["options"][0] == {"id": "tackle", "kind": "forget", "power": 35, "type_name": "NORMAL", "uses_left": 12, "keys": ["A"]}
    assert keys_by_option(battle) == {"tackle": ["A"], "watergun": ["A"], "skip": ["DOWN", "A"]}  # the game won't forget Cut
    assert battle["input_ready"] is True and battle["options"] == []


def test_stop_learning_is_the_same_question_with_yes_and_no_swapped(tmp_path):
    env, fake = make_battle_env(tmp_path)
    ask_to_learn(fake, at=SYMBOLS.learn_move_stop, box_open=True, cursor=1)
    assert keys_by_option(env.observe().state["battle"]) == {"tackle": ["A"], "watergun": ["A"], "skip": ["UP", "A"]}


def test_the_move_list_is_walked_from_its_own_cursor_once_it_has_faded_in(tmp_path):
    env, fake = make_battle_env(tmp_path)
    ask_to_learn(fake, at=SYMBOLS.learn_move_ask, box_open=False)
    waiting = env.observe().state["battle"]
    assert waiting["learn_move"]["options"] == [] and waiting["input_ready"] is False
    fake.poke(SYMBOLS.main_callback2, struct.pack("<I", SYMBOLS.cb2_move_list))
    fake.poke(SYMBOLS.tasks, struct.pack("<IB", SYMBOLS.task_move_list, 1))
    fake.poke(SYMBOLS.move_list_cursor, bytes([1]))
    fake.poke(SYMBOLS.palette_fade + sym.PALETTE_FADE_FLAGS, bytes([sym.PALETTE_FADE_ACTIVE]))
    assert env.observe().state["battle"]["learn_move"]["options"] == []
    fake.poke(SYMBOLS.palette_fade + sym.PALETTE_FADE_FLAGS, bytes([0]))
    assert keys_by_option(env.observe().state["battle"]) == {"tackle": ["UP", "A"], "watergun": ["DOWN", "A"], "skip": ["DOWN", "DOWN", "DOWN", "A"]}


@pytest.mark.parametrize("at", [SYMBOLS.learn_move_ask - 7, SYMBOLS.learn_move_stop + 5])
def test_the_script_around_the_prompt_is_not_the_prompt(tmp_path, at):
    env, fake = make_battle_env(tmp_path)
    ask_to_learn(fake, at=at, box_open=True)
    assert "learn_move" not in env.observe().state["battle"]


def run_task(fake, function, data=()):
    fake.poke(SYMBOLS.tasks, struct.pack("<IB3x16H", function, 1, *data, *[0] * (16 - len(data))))


def evolving(learn_state, yes_state):
    data = [0] * 16
    data[sym.EVO_STATE], data[sym.EVO_LEARN_STATE], data[sym.EVO_YES_STATE], data[sym.EVO_PARTY_SLOT] = sym.EVO_REPLACE_MOVE, learn_state, yes_state, 1
    return data


def test_the_prompt_after_an_evolution_is_read_from_the_evolution_scene(tmp_path):
    env, fake = make_battle_env(tmp_path)
    ask_to_learn(fake, at=0, box_open=False, cursor=1)  # the battle's script is done
    run_task(fake, SYMBOLS.task_evolution, evolving(sym.EVO_LEARN_BOX, sym.EVO_LEARN_OPEN_LIST))
    battle = env.observe().state["battle"]
    assert battle["learn_move"]["new"]["id"] == "ember" and battle["input_ready"] is True
    assert keys_by_option(battle) == {"tackle": ["UP", "A"], "watergun": ["UP", "A"], "skip": ["A"]}
    run_task(fake, SYMBOLS.task_evolution, evolving(sym.EVO_LEARN_BOX, sym.EVO_YES_STOPS))
    assert keys_by_option(env.observe().state["battle"]) == {"tackle": ["A"], "watergun": ["A"], "skip": ["UP", "A"]}
    run_task(fake, SYMBOLS.task_evolution, evolving(sym.EVO_LEARN_PRINT, sym.EVO_LEARN_OPEN_LIST))
    waiting = env.observe().state["battle"]
    assert waiting["learn_move"]["options"] == [] and waiting["input_ready"] is False
    run_task(fake, SYMBOLS.task_evolution, evolving(sym.EVO_LEARN_PRINT - 1, 0))  # "X is trying to learn Ember."
    assert "learn_move" not in env.observe().state["battle"]


PARTY_MENU, SUMMARY = 0x02032000, 0x02033000


def teach_from_the_menu(tmp_path):
    """The party menu is open to teach the second Pokemon Ember, and no battle is on."""
    env, fake = make_battle_env(tmp_path)
    ask_to_learn(fake, at=0, box_open=False)
    fake.poke(SYMBOLS.main_flags, bytes([0]))
    fake.poke(SYMBOLS.main_callback1, struct.pack("<I", 0))  # the overworld is not running
    fake.poke(SYMBOLS.party_menu_internal, struct.pack("<I", PARTY_MENU))
    fake.poke(SYMBOLS.party_menu_slot, bytes([1]))
    fake.poke(SYMBOLS.party_menu_move, struct.pack("<H", EMBER))
    fake.poke(SYMBOLS.move_to_learn, struct.pack("<H", 0))
    return env, fake


def test_a_move_taught_from_the_party_menu_asks_the_same(tmp_path):
    env, fake = teach_from_the_menu(tmp_path)
    assert env.observe().state["context"] == "busy"
    printer = SYMBOLS.text_printer + sym.PARTY_MENU_PRINTER * sym.PRINTER_SIZE + sym.PRINTER_ACTIVE
    for text in SYMBOLS.party_learn_texts:
        run_task(fake, text)
        fake.poke(printer, bytes([1, 0]))  # printing
        assert env.observe().state["learn_move"]["options"] == []
        fake.poke(printer, bytes([1, 2]))  # waiting for a press
        assert keys_by_option(env.observe().state) == {"tackle": ["A"], "watergun": ["A"], "skip": ["A"]}
    fake.poke(SYMBOLS.yes_no_cursor, bytes([1]))
    run_task(fake, SYMBOLS.party_learn_ask)
    state = env.observe().state
    assert state["context"] == "menu" and "menu" not in state and "battle" not in state
    assert state["learn_move"]["new"] == {"id": "ember", "power": 40, "type_name": "FIRE", "uses": 25}
    assert keys_by_option(state) == {"tackle": ["UP", "A"], "watergun": ["UP", "A"], "skip": ["A"]}
    run_task(fake, SYMBOLS.party_learn_stop)
    assert keys_by_option(env.observe().state) == {"tackle": ["A"], "watergun": ["A"], "skip": ["UP", "A"]}


def test_the_prompt_stays_up_between_the_party_menu_and_the_move_list(tmp_path):
    env, fake = teach_from_the_menu(tmp_path)
    word = lambda value: struct.pack("<I", value)

    def waiting():
        state = env.observe().state
        return state["context"] == "menu" and state["learn_move"]["options"] == []

    run_task(fake, SYMBOLS.task_party_menu_close)
    assert env.observe().state["context"] == "busy", "the party menu closing on anything else"
    fake.poke(PARTY_MENU + sym.PARTY_MENU_EXIT, word(SYMBOLS.cb2_party_learn_to_list))
    assert waiting()
    run_task(fake, 0)
    fake.poke(SYMBOLS.summary_screen, word(SUMMARY))
    assert env.observe().state["context"] == "busy", "an ordinary summary screen"
    fake.poke(SUMMARY + sym.SUMMARY_RETURN, word(SYMBOLS.cb2_party_learn_from_list))
    assert waiting()
    run_task(fake, SYMBOLS.task_move_list)
    fake.poke(SYMBOLS.main_callback2, word(SYMBOLS.cb2_move_list))
    fake.poke(SYMBOLS.move_list_cursor, bytes([2]))
    assert keys_by_option(env.observe().state) == {"tackle": ["UP", "UP", "A"], "watergun": ["A"], "skip": ["DOWN", "DOWN", "A"]}
    run_task(fake, 0)
    fake.poke(SYMBOLS.summary_screen, word(0))
    fake.poke(SYMBOLS.main_callback2, word(SYMBOLS.cb2_party_learn_from_list))
    assert waiting()
    fake.poke(SYMBOLS.main_callback2, word(SYMBOLS.cb2_party_menu_open))
    assert env.observe().state["context"] == "busy", "the party menu opening for anything else"
    fake.poke(PARTY_MENU + sym.PARTY_MENU_TASK, word(SYMBOLS.party_learn_return))
    assert waiting()


def test_adapter_state_exposes_the_inventory(tmp_path):
    env, _ = make_battle_env(tmp_path)
    inventory = env.observe().state["inventory"]
    assert inventory["items"] == [{"id": POTION, "name": "potion", "role": "heal_hp", "strength": 20, "count": 2}]
    assert inventory["poke_balls"] == [{"id": POKE_BALL, "name": "poke_ball", "role": "catch", "strength": 9, "count": 5}]


# The deterministic helpers over plain snapshots


def snapshot(options, *, opponent=None, active=None, inventory=None):
    battle = {"options": options, "opponent": opponent or {"hp": 18, "max_hp": 18, "catchable": True}}
    if active:
        battle["active"] = active
    state = {"context": "battle", "battle": battle}
    if inventory is not None:
        state["inventory"] = inventory
    return state


def test_best_move_picks_the_super_effective_attack_and_skips_empty_pp():
    state = snapshot([
        {"id": "tackle", "kind": "attack", "power": 35, "uses_left": 35, "effectiveness": 1.0},
        {"id": "watergun", "kind": "attack", "power": 40, "uses_left": 15, "effectiveness": 2.0},
        {"id": "ember", "kind": "attack", "power": 40, "uses_left": 0, "effectiveness": 2.0},
    ], opponent={"hp": 18, "type_names": ["FIRE"]})
    move = battle_decisions.best_move(state["battle"])
    assert move["id"] == "watergun"


def test_best_move_never_picks_an_immune_move_over_a_neutral_one():
    state = snapshot([
        {"id": "thunderbolt", "kind": "attack", "power": 90, "uses_left": 10, "effectiveness": 0.0},
        {"id": "tackle", "kind": "attack", "power": 35, "uses_left": 35, "effectiveness": 1.0},
    ])
    assert battle_decisions.best_move(state["battle"])["id"] == "tackle"


def test_choose_option_defaults_to_the_grounded_move_with_its_keys():
    state = snapshot([
        {"id": "growl", "kind": "status", "power": 0, "uses_left": 40, "keys": ["A", "RIGHT", "A"]},
        {"id": "tackle", "kind": "attack", "power": 35, "uses_left": 35, "keys": ["A", "A"], "effectiveness": 1.0},
    ], opponent={"hp": 18, "catchable": False})
    choice = battle_decisions.choose_option(state["battle"], "defeat", state.get("inventory"))
    assert choice["option"] == "tackle" and choice["keys"] == ["A", "A"] and "grounded" in choice["why"]


def test_choose_option_catch_uses_a_ball_from_the_bag():
    inventory = {"pockets": {"poke_balls": [{"id": POKE_BALL, "name": "poke_ball", "role": "catch", "strength": 9, "count": 5}], "items": [{"id": POTION, "name": "potion", "role": "heal_hp", "strength": 20, "count": 1}]}}
    state = snapshot([
        {"id": "tackle", "kind": "attack", "power": 35, "uses_left": 35, "effectiveness": 1.0},
        {"id": "bag", "kind": "item", "keys": ["RIGHT", "A"]},
    ], opponent={"hp": 18, "max_hp": 18, "catchable": True}, inventory=inventory)
    choice = battle_decisions.choose_option(state["battle"], "catch", inventory)
    assert choice["option"] == "bag" and choice["item"] == "poke_ball" and choice["keys"] == ["RIGHT", "A"]


def test_choose_option_catch_never_picks_a_knockout_move():
    inventory = {"pockets": {"items": []}}  # no balls: fight, but not with a move that could KO
    state = snapshot([
        {"id": "tackle", "kind": "attack", "power": 35, "uses_left": 35, "effectiveness": 1.0},
        {"id": "growl", "kind": "status", "power": 0, "uses_left": 40, "effectiveness": 1.0},
    ], opponent={"hp": 10, "max_hp": 18, "catchable": True}, inventory=inventory)
    choice = battle_decisions.choose_option(state["battle"], "catch", inventory)
    assert choice["option"] == "growl"  # tackle could knock the catch target out


def test_choose_option_heals_when_badly_hurt_and_a_potion_is_in_the_bag():
    inventory = {"pockets": {"items": [{"id": POTION, "name": "potion", "role": "heal_hp", "strength": 20, "count": 2}]}}
    state = snapshot(
        [{"id": "tackle", "kind": "attack", "power": 35, "uses_left": 35, "effectiveness": 1.0},
         {"id": "bag", "kind": "item", "keys": ["RIGHT", "A"]}],
        opponent={"hp": 18, "catchable": False},
        active={"hp": 4, "max_hp": 20, "hp_pct": 20.0, "status": []},
        inventory=inventory,
    )
    choice = battle_decisions.choose_option(state["battle"], "defeat", inventory)
    assert choice["option"] == "bag" and choice["item"] == "potion"


def test_choose_option_uses_a_status_heal_when_afflicted():
    inventory = {"pockets": {"items": [{"id": PARLYZ_HEAL, "name": "parlyz_heal", "role": "cure_status", "strength": 1, "count": 1}]}}
    state = snapshot(
        [{"id": "tackle", "kind": "attack", "power": 35, "uses_left": 35, "effectiveness": 1.0},
         {"id": "bag", "kind": "item", "keys": ["RIGHT", "A"]}],
        opponent={"hp": 18, "catchable": False},
        active={"hp": 20, "max_hp": 20, "hp_pct": 100.0, "status": ["paralysis"]},
        inventory=inventory,
    )
    choice = battle_decisions.choose_option(state["battle"], "defeat", inventory)
    assert choice["option"] == "bag" and choice["item"] == "parlyz_heal"


def test_choose_option_without_options_or_uses_confirms():
    assert battle_decisions.choose_option({"options": []})["option"] is None
    state = snapshot([{"id": "tackle", "kind": "attack", "power": 35, "uses_left": 0}])
    choice = battle_decisions.choose_option(state["battle"], "defeat")
    assert choice["option"] is None and "no option has uses left" in choice["why"]


def test_choose_option_is_deterministic():
    inventory = {"pockets": {"poke_balls": [{"id": POKE_BALL, "name": "poke_ball", "role": "catch", "strength": 9, "count": 1}]}}
    state = snapshot([
        {"id": "tackle", "kind": "attack", "power": 35, "uses_left": 35, "effectiveness": 1.0},
        {"id": "watergun", "kind": "attack", "power": 40, "uses_left": 15, "effectiveness": 2.0},
        {"id": "bag", "kind": "item", "keys": ["RIGHT", "A"]},
    ])
    first = battle_decisions.choose_option(state["battle"], "defeat", inventory)
    assert all(battle_decisions.choose_option(state["battle"], "defeat", inventory) == first for _ in range(5))
    assert first["option"] == "watergun"


def test_harness_falls_back_to_the_deterministic_pick_on_a_bad_reply():
    from agents.harness.specialists import Specialists
    from agents.models import ScriptedModel

    model = ScriptedModel(lambda messages: "{}")  # names no option
    battle = {
        "options": [
            {"id": "growl", "kind": "status", "power": 0, "uses_left": 40, "keys": ["A", "RIGHT", "A"]},
            {"id": "tackle", "kind": "attack", "power": 35, "uses_left": 35, "keys": ["A", "A"], "effectiveness": 1.0},
        ],
        "opponent": {"hp": 18, "max_hp": 18, "catchable": False},
    }
    handled = Specialists(model).battle({"context": "battle", "battle": battle}, {"confirm": "A", "cancel": "B"}, "defeat")
    assert handled.events[0]["choice"] == "tackle" and "deterministic" in handled.events[0]["why"]
    keys = []
    try:
        while True:
            keys.append(next(handled.run.steps).key)
    except StopIteration:
        pass
    assert keys == ["A", "A"]  # the adapter's own keys for tackle


# Switching to another party member, on RAM laid out as each screen of it was found on the ROM (tests/test_firered_rom.py)

PIDGEY, RATTATA = 16, 19


@pytest.fixture
def fight(tmp_path):
    """A trainer battle at its menu: Squirtle out, then Pidgey, a fainted Rattata, and a second Pidgey."""
    env, fake = make_battle_env(tmp_path, trainer=True)
    fake.poke(SYMBOLS.battle_moves + TACKLE * sym.MOVE_SIZE + sym.MOVE_POWER, bytes([35]))
    fake.give_mon(0, SQUIRTLE, (WATER_GUN, TACKLE), personality=40)
    fake.give_mon(1, PIDGEY, (TACKLE,), level=9, hp=21, max_hp=25, personality=900, pp=(30,))
    fake.give_mon(2, RATTATA, (TACKLE,), hp=0, personality=7)
    fake.give_mon(3, PIDGEY, (TACKLE,), hp=12, personality=33)
    return env, fake


def switches(env):
    return {o["id"]: o["keys"] for o in env.observe().state["battle"]["options"] if o["kind"] in ("switch", "stay", "flee")}


def party_screen(fake, task, *, opened_for=sym.PARTY_CHOOSE, cursor=0, menu_cursor=0):
    fake.poke(SYMBOLS.controller_func, struct.pack("<I", 0))
    fake.poke(SYMBOLS.main_callback2, struct.pack("<I", SYMBOLS.cb2_party_screen))
    fake.poke(SYMBOLS.tasks, struct.pack("<IB", task, 1))
    fake.poke(SYMBOLS.party_menu_action, bytes([opened_for]))
    fake.poke(SYMBOLS.party_menu_slot, bytes([cursor]))
    fake.poke(SYMBOLS.yes_no_cursor, bytes([menu_cursor]))


def test_members_that_can_fight_are_options_of_the_battle_menu(fight):
    env, _ = fight
    option = next(o for o in env.observe().state["battle"]["options"] if o["kind"] == "switch")
    assert {k: option[k] for k in ("name", "level", "hp", "max_hp", "keys")} == {"name": "PIDGEY", "level": 9, "hp": 21, "max_hp": 25, "keys": ["DOWN", "A"]}
    assert option["moves"] == [{"id": "tackle", "power": 35, "uses_left": 30, "effectiveness": 1.0}]
    # two of a kind are numbered by what does not change: the personality, 33 before 900
    assert list(switches(env)) == ["switch to pidgey 2", "switch to pidgey"]


def test_a_party_of_one_an_egg_and_a_double_battle_offer_no_switch(fight, tmp_path):
    env, fake = fight
    for slot in (1, 3):
        fake.poke(SYMBOLS.player_party + slot * sym.MON_SIZE + sym.MON_FLAGS, bytes([sym.MON_IS_EGG]))
    assert switches(env) == {}
    for slot in (1, 3):
        fake.poke(SYMBOLS.player_party + slot * sym.MON_SIZE + sym.MON_FLAGS, bytes([0]))
    assert len(switches(env)) == 2
    fake.poke(SYMBOLS.battle_type_flags, struct.pack("<I", sym.BATTLE_TYPE_TRAINER | sym.BATTLE_TYPE_DOUBLE))
    assert switches(env) == {}
    alone, _ = make_battle_env(tmp_path / "alone")
    assert [o["id"] for o in alone.observe().state["battle"]["options"]] == ["watergun", "tackle", "bag", "run"]


def test_the_party_screen_leads_to_a_member_by_its_row(fight):
    env, fake = fight
    party_screen(fake, SYMBOLS.task_choose_member)
    assert switches(env) == {"stay": ["B"], "switch to pidgey 2": ["DOWN", "A"], "switch to pidgey": ["DOWN", "DOWN", "DOWN", "A"]}
    battle = env.observe().state["battle"]
    assert (battle["menu"], battle["cursor"], battle["input_ready"], battle["message"]) == ("party", 0, True, "")
    party_screen(fake, SYMBOLS.task_choose_member, cursor=7)  # on CANCEL, one row under the last member
    assert switches(env)["switch to pidgey"] == ["UP", "A"]
    party_screen(fake, SYMBOLS.task_member_menu, cursor=3, menu_cursor=1)
    assert switches(env) == {"stay": ["B"], "switch to pidgey 2": ["B"], "switch to pidgey": ["UP", "A"]}


def test_a_member_keeps_its_id_when_the_screen_shows_another_order(fight):
    """The first Pidgey is out: the game puts it first on the party screen, and the starter in its place."""
    env, fake = fight
    fake.poke(SYMBOLS.battler_party_indexes, struct.pack("<H", 1))
    assert list(switches(env)) == ["switch to squirtle", "switch to pidgey"]
    fake.give_mon(0, PIDGEY, (TACKLE,), hp=21, personality=900)
    fake.give_mon(1, SQUIRTLE, (TACKLE,), personality=40)
    party_screen(fake, SYMBOLS.task_choose_member)
    assert list(switches(env)) == ["stay", "switch to squirtle", "switch to pidgey"]


def test_what_the_party_screen_was_opened_for_decides_what_it_offers(fight):
    env, fake = fight
    party_screen(fake, SYMBOLS.task_choose_member, opened_for=sym.PARTY_MUST_CHOOSE)
    assert list(switches(env)) == ["switch to pidgey 2", "switch to pidgey"]  # after a faint: no way back
    for opened_for in (sym.PARTY_CANT_SWITCH, sym.PARTY_ABILITY_HOLDS):
        party_screen(fake, SYMBOLS.task_choose_member, opened_for=opened_for)
        assert list(switches(env)) == ["stay"]
    party_screen(fake, SYMBOLS.task_choose_member, opened_for=sym.PARTY_USE_ITEM)
    assert switches(env) == {}  # an item is being used, not a switch made
    party_screen(fake, SYMBOLS.task_choose_member)
    fake.poke(SYMBOLS.palette_fade + sym.PALETTE_FADE_FLAGS, bytes([sym.PALETTE_FADE_ACTIVE]))
    assert switches(env) == {} and env.observe().state["battle"]["input_ready"] is False


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        (SYMBOLS.will_change_ask, {"stay": ["DOWN", "A"], "switch to pidgey 2": ["A"], "switch to pidgey": ["A"]}),
        (SYMBOLS.use_next_ask, {"switch to pidgey 2": ["A"], "switch to pidgey": ["A"], "run": ["DOWN", "A"]}),
    ],
)
def test_the_two_questions_are_answered_by_the_same_options(fight, script, expected):
    env, fake = fight
    fake.poke(SYMBOLS.controller_func, struct.pack("<I", 0))
    fake.poke(SYMBOLS.battle_script, struct.pack("<I", script))
    assert switches(env) == {}  # the box is not up yet
    fake.poke(SYMBOLS.battle_yes_no_cursor - 1, bytes([sym.YES_NO_BOX_OPEN, 0]))
    assert switches(env) == expected
    fake.poke(SYMBOLS.battle_mons + sym.BATTLER_SIZE + sym.BM_HP, struct.pack("<H", 0))
    option = next(o for o in env.observe().state["battle"]["options"] if o["kind"] == "switch")
    assert "effectiveness" not in option["moves"][0]  # the opponent it was worked out against has fainted


def test_the_layout_table_lists_what_sits_at_each_place():
    letters = ["".join("GAEM"[kind] for kind in order) for order in sym.SUBSTRUCT_ORDERS]
    assert letters == (
        "GAEM GAME GEAM GEMA GMAE GMEA AGEM AGME AEGM AEMG AMGE AMEG "
        "EGAM EGMA EAGM EAMG EMGA EMAG MGAE MGEA MAGE MAEG MEGA MEAG"
    ).split()


def message_env(tmp_path):
    """A battle with no menu open, so only a message printer can take input."""
    env, fake = make_battle_env(tmp_path)
    fake.poke(SYMBOLS.controller_func, struct.pack("<I", 0x080E835D))  # the tutorial's handler while Oak talks
    return env, fake


def set_printer(fake, window, active, state):
    fake.poke(SYMBOLS.text_printer + window * sym.PRINTER_SIZE + sym.PRINTER_ACTIVE, bytes([active, state]))


@pytest.mark.parametrize("window", [sym.BATTLE_PRINTER, sym.OAK_PRINTER])
@pytest.mark.parametrize("active, state, ready", [(1, 1, True), (1, 2, True), (1, 3, True), (1, 0, False), (1, 4, False), (1, 5, False), (0, 2, False)])
def test_a_battle_message_is_ready_only_while_its_printer_waits(tmp_path, window, active, state, ready):
    env, fake = message_env(tmp_path)
    set_printer(fake, window, active, state)
    assert env.observe().state["battle"]["input_ready"] is ready


def test_oaks_printer_is_at_the_address_read_from_the_game():
    assert SYMBOLS.text_printer + sym.OAK_PRINTER * sym.PRINTER_SIZE == 0x02020394


def test_oaks_text_box_decides_over_the_message_window_it_covers(tmp_path):
    env, fake = message_env(tmp_path)
    set_printer(fake, sym.BATTLE_PRINTER, 1, 2)
    set_printer(fake, sym.OAK_PRINTER, 1, 0)  # Oak's text is still printing
    assert env.observe().state["battle"]["input_ready"] is False
    set_printer(fake, sym.OAK_PRINTER, 0, 0)  # and done
    assert env.observe().state["battle"]["input_ready"] is True
