"""The FireRed symbol table against pret/pokefirered, offline: no ROM, no network.

This shows that the table matches pret's build, not that it was verified on a real ROM; that is
tests/test_firered_rom.py and the table's `verified` flag.
"""

from __future__ import annotations

import dataclasses
import struct
from collections.abc import Mapping
from pathlib import Path

import pytest

from environments.pokemon_firered import FireRedConfig, FireRedEnv
from environments.pokemon_firered import symbols as sym
from environments.protocol import ObservationMode
from tests.fake_gba import FakeGBA

REV0, REV1 = sym.TABLES[("BPRE", 0)], sym.TABLES[("BPRE", 1)]
THUMB = 1  # a pointer to a Thumb function is its address + 1

# (field, pret symbol, offset from it, the symbol in revision 0, in revision 1). The addresses are copied from
# pokefirered.sym and pokefirered_rev1.sym of pret/pokefirered at 3b401eaf14f193946899eb7c056d5ac02a470126 (its `symbols`
# branch). The offsets are from the source at ce6406d8c2eaf46d543c8a2606de0c3cb1951982: struct fields from the headers,
# and places in a battle script from assembling data/battle_scripts_1.s.
PRET = [
    ("save_block1_ptr", "gSaveBlock1Ptr", 0, 0x03005008, 0x03005008),
    ("save_block2_ptr", "gSaveBlock2Ptr", 0, 0x0300500C, 0x0300500C),
    ("player_party_count", "gPlayerPartyCount", 0, 0x02024029, 0x02024029),
    ("player_party", "gPlayerParty", 0, 0x02024284, 0x02024284),
    ("object_events", "gObjectEvents", 0, 0x02036E38, 0x02036E38),
    ("map_header", "gMapHeader", 0, 0x02036DFC, 0x02036DFC),
    ("map_groups", "gMapGroups", 0, 0x083526A8, 0x08352718),
    ("backup_map_layout", "VMap", 0, 0x03005040, 0x03005040),
    ("main_flags", "gMain", 0x439, 0x030030F0, 0x030030F0),
    ("main_callback1", "gMain", 0, 0x030030F0, 0x030030F0),
    ("main_callback2", "gMain", 0x4, 0x030030F0, 0x030030F0),
    ("battle_mons", "gBattleMons", 0, 0x02023BE4, 0x02023BE4),
    ("battle_type_flags", "gBattleTypeFlags", 0, 0x02022B4C, 0x02022B4C),
    ("battle_moves", "gBattleMoves", 0, 0x08250C04, 0x08250C74),
    ("move_names", "gMoveNames", 0, 0x08247094, 0x08247104),
    ("string_var4", "gStringVar4", 0, 0x02021D18, 0x02021D18),
    ("action_cursor", "gActionSelectionCursor", 0, 0x02023FF8, 0x02023FF8),
    ("move_cursor", "gMoveSelectionCursor", 0, 0x02023FFC, 0x02023FFC),
    ("controller_func", "gBattlerControllerFuncs", 0, 0x03004FE0, 0x03004FE0),
    ("battle_text", "gDisplayedStringBattle", 0, 0x0202298C, 0x0202298C),
    ("tasks", "gTasks", 0, 0x03005090, 0x03005090),
    ("easy_chat_screen", "sEasyChatScreen", 0, 0x0203ACE8, 0x0203ACE8),
    ("yes_no_cursor", "sMenu", 0x2, 0x0203ADE4, 0x0203ADE4),  # menu.c's struct Menu; another file has a static of the same name
    ("battle_main_func", "gBattleMainFunc", 0, 0x03004F84, 0x03004F84),
    ("text_printer", "sTextPrinters", 0, 0x02020034, 0x02020034),
    ("input_locked", "sLockFieldControls", 0, 0x03000F9C, 0x03000F9C),
    ("battle_script", "gBattlescriptCurrInstr", 0, 0x02023D74, 0x02023D74),
    ("battle_yes_no_cursor", "gBattleCommunication", 0x1, 0x02023E82, 0x02023E82),
    ("learn_move_state", "gBattleScripting", 0x1F, 0x02023FC4, 0x02023FC4),
    ("battle_struct", "gBattleStruct", 0, 0x02023FE8, 0x02023FE8),
    ("move_to_learn", "gMoveToLearn", 0, 0x02024022, 0x02024022),
    ("move_list_cursor", "sMoveSelectionCursorPos", 0, 0x0203B16D, 0x0203B16D),
    ("palette_fade", "gPaletteFade", 0, 0x02037AB8, 0x02037AB8),
    ("party_menu_internal", "sPartyMenuInternal", 0, 0x0203B09C, 0x0203B09C),
    ("party_menu_slot", "gPartyMenu", 0x9, 0x0203B0A0, 0x0203B0A0),
    ("party_menu_action", "gPartyMenu", 0xB, 0x0203B0A0, 0x0203B0A0),
    ("party_menu_move", "gPartyMenu", 0xE, 0x0203B0A0, 0x0203B0A0),
    ("summary_screen", "sMonSummaryScreen", 0, 0x0203B140, 0x0203B140),
    ("battler_party_indexes", "gBattlerPartyIndexes", 0, 0x02023BCE, 0x02023BCE),
    ("choose_action", "HandleInputChooseAction", THUMB, 0x0802E438, 0x0802E44C),  # battle_controller_player.c
    ("choose_action", "HandleInputChooseAction", THUMB, 0x080E763C, 0x080E7650),  # battle_controller_oak_old_man.c
    ("choose_move", "HandleInputChooseMove", THUMB, 0x0802EA10, 0x0802EA24),
    ("choose_move", "OakOldManHandleInputChooseMove", THUMB, 0x080E7988, 0x080E799C),
    ("learn_move_ask", "BattleScript_AskToLearnMove", 0x11, 0x081D8A1B, 0x081D8A8B),
    ("learn_move_stop", "BattleScript_AskToLearnMove", 0x20, 0x081D8A1B, 0x081D8A8B),
    ("cb2_move_list", "CB2_RunPokemonSummaryScreen", THUMB, 0x08137EE8, 0x08137F60),
    ("task_move_list", "Task_InputHandler_SelectOrForgetMove", THUMB, 0x081393D4, 0x0813944C),
    ("task_evolution", "Task_EvolutionScene", THUMB, 0x080CE8DC, 0x080CE8F0),
    ("party_learn_ask", "Task_HandleReplaceMoveYesNoInput", THUMB, 0x08125DBC, 0x08125E34),
    ("party_learn_stop", "Task_HandleStopLearningMoveYesNoInput", THUMB, 0x08126170, 0x081261E8),
    ("party_learn_texts", "Task_ReplaceMoveYesNo", THUMB, 0x08125D88, 0x08125E00),
    ("party_learn_texts", "Task_ShowSummaryScreenToForgetMove", THUMB, 0x08125E1C, 0x08125E94),
    ("party_learn_texts", "Task_StopLearningMoveYesNo", THUMB, 0x0812613C, 0x081261B4),
    ("party_learn_return", "Task_ReturnToPartyMenuWhileLearningMove", THUMB, 0x08125F14, 0x08125F8C),
    ("cb2_party_learn_to_list", "CB2_ShowSummaryScreenToForgetMove", THUMB, 0x08125E4C, 0x08125EC4),
    ("cb2_party_learn_from_list", "CB2_ReturnToPartyMenuWhileLearningMove", THUMB, 0x08125E84, 0x08125EFC),
    ("task_party_menu_close", "Task_ClosePartyMenuAndSetCB2", THUMB, 0x0811FAB4, 0x0811FB2C),
    ("cb2_party_menu_open", "CB2_InitPartyMenu", THUMB, 0x0811EBD0, 0x0811EC48),
    ("use_next_ask", "BattleScript_HandleFaintedMon", 0x35, 0x081D869D, 0x081D870D),
    ("will_change_ask", "BattleScript_FaintedMonTryChoose", 0x69, 0x081D86E6, 0x081D8756),
    ("cb2_party_screen", "CB2_UpdatePartyMenu", THUMB, 0x0811EBA0, 0x0811EC18),
    ("task_choose_member", "Task_HandleChooseMonInput", THUMB, 0x0811FB28, 0x0811FBA0),
    ("task_member_menu", "Task_HandleSelectionMenuInput", THUMB, 0x08122C5C, 0x08122CD4),
    ("battle_data_loading", "BeginBattleIntroDummy", THUMB, 0x080123BC, 0x080123D0),
    ("battle_data_loading", "BeginBattleIntro", THUMB, 0x080123C0, 0x080123D4),
    ("battle_data_loading", "BattleIntroGetMonsData", THUMB, 0x08012FAC, 0x08012FC0),
    ("battle_data_loading", "BattleIntroPrepareBackgroundSlide", THUMB, 0x08013020, 0x08013034),
    ("battle_data_loading", "BattleIntroDrawTrainersOrMonsSprites", THUMB, 0x08013070, 0x08013084),
    ("cb1_overworld", "CB1_Overworld", THUMB, 0x08056534, 0x08056548),
    ("task_yes_no", "Task_YesNoMenu_HandleInput", THUMB, 0x0809CE54, 0x0809CE68),
    ("task_shop_menu", "Task_ShopMenu", THUMB, 0x0809AC10, 0x0809AC24),
    ("task_start_menu", "Task_StartMenuHandleInput", THUMB, 0x0806F1F0, 0x0806F204),
    ("cb2_easy_chat", "CB2_EasyChatScreen", THUMB, 0x080FEC0C, 0x080FEC84),
    ("task_easy_chat", "Task_RunEasyChat", THUMB, 0x080FEC90, 0x080FED08),
    ("cb2_screens", "CB2_BuyMenu", THUMB, 0x0809ADE4, 0x0809ADF8),
    ("cb2_screens", "CB2_NamingScreen", THUMB, 0x0809FB70, 0x0809FB84),
    ("cb2_screens", "CB2_UpdatePartyMenu", THUMB, 0x0811EBA0, 0x0811EC18),
    ("cb2_screens", "CB2_BagMenuRun", THUMB, 0x08107EE0, 0x08107F58),
    ("cb2_screens", "CB2_TrainerCard", THUMB, 0x08089070, 0x08089084),
    ("cb2_screens", "CB2_InitTrainerCard", THUMB, 0x080895B8, 0x080895CC),
    ("cb2_screens", "CB2_InitOptionMenu", THUMB, 0x0808835C, 0x08088370),
]
NOT_SYMBOLS = {"text_box_tiles"}  # a place in the heap; see test_the_text_box_tilemap_is_the_fourth_heap_block
ADDRESS_FIELDS = [f.name for f in dataclasses.fields(sym.Symbols) if f.name not in ("game_code", "revision", "verified")]


def addresses(table: sym.Symbols, field: str) -> set[int]:
    value = getattr(table, field)
    return {value} if isinstance(value, int) else set(value)


def in_rom(address: int) -> bool:
    return 0x08000000 <= address < 0x09000000


@pytest.mark.parametrize("revision", [0, 1])
@pytest.mark.parametrize("field", sorted({row[0] for row in PRET}))
def test_every_address_matches_pret(field, revision):
    expected = {row[3 + revision] + row[2] for row in PRET if row[0] == field}
    assert addresses(sym.lookup("BPRE", revision), field) == expected


def test_every_address_field_is_compared():
    assert {row[0] for row in PRET} | NOT_SYMBOLS == set(ADDRESS_FIELDS)


def test_the_text_box_tilemap_is_the_fourth_heap_block():
    """InitOverworldBgs resets the heap and allocates three tilemaps before BG0's; the box is at tile (2, 15), its frame one out."""
    heap, header, tilemap, row = 0x02000000, 0x10, 0x800, 32 * 2
    bg0 = heap + 3 * (header + tilemap) + header
    assert REV0.text_box_tiles == REV1.text_box_tiles == bg0 + 14 * row + 1 * 2


# Structure and parity


@pytest.mark.parametrize("key", sorted(sym.TABLES))
def test_a_table_is_filed_under_its_own_identity(key):
    table = sym.lookup(*key)
    assert (table.game_code, table.revision) == key


@pytest.mark.parametrize("table", [REV0, REV1], ids=["rev0", "rev1"])
def test_every_address_is_in_a_memory_the_game_has(table):
    for field in ADDRESS_FIELDS:
        assert addresses(table, field), field
        for address in addresses(table, field):
            assert 0x02000000 <= address < 0x02040000 or 0x03000000 <= address < 0x03008000 or in_rom(address), field


def test_ram_is_shared_and_every_rom_address_moved():
    """So a ROM address left out of revision 1's table, and taken from revision 0's, fails here."""
    for field in ADDRESS_FIELDS:
        old, new = addresses(REV0, field), addresses(REV1, field)
        assert len(old) == len(new), field
        if any(map(in_rom, old | new)):
            assert all(map(in_rom, old | new)) and not old & new, field
        else:
            assert old == new, field


def test_the_full_screen_menus_have_the_same_names():
    assert list(REV0.cb2_screens.values()) == list(REV1.cb2_screens.values())
    for table in (REV0, REV1):
        assert table.cb2_screens[table.cb2_party_screen] == "party screen"


def test_no_rom_address_is_a_module_constant():
    """A constant would be read for every revision; an address belongs in the table."""

    def numbers(value):
        if isinstance(value, Mapping):
            value = [*value.keys(), *value.values()]
        if isinstance(value, (tuple, list, set, frozenset)):
            return [n for item in value for n in numbers(item)]
        return [value] if isinstance(value, int) else []

    for name, value in vars(sym).items():
        if name.isupper() and name != "TABLES":
            assert not any(map(in_rom, numbers(value))), name


# Offsets and flag ids: pret's include/global.h and include/constants/flags.h


def test_saveblock1_offsets():
    assert (sym.SB1_POS_X, sym.SB1_POS_Y) == (0x0, 0x2)  # struct Coords16 pos
    assert (sym.SB1_MAP_GROUP, sym.SB1_MAP_NUM) == (0x4, 0x5)  # struct WarpData location
    assert (sym.SB1_FLAGS, sym.SB1_VARS) == (0x0EE0, 0x1000)
    assert sym.SB2_ENCRYPTION_KEY == 0x0F20
    flags_count = 0x900
    assert sym.SB1_FLAGS + flags_count // 8 == sym.SB1_VARS  # vars[] follows flags[]


def test_bag_pockets_are_contiguous_and_sized_as_in_pret():
    assert {name: count for name, (_, count) in sym.SB1_BAG_POCKETS.items()} == {"items": 42, "key_items": 30, "poke_balls": 13, "tmhm": 58, "berries": 43}
    assert sym.SB1_BAG_POCKETS["key_items"] == (sym.SB1_KEY_ITEMS, sym.KEY_ITEM_SLOTS)
    at = 0x0310
    for offset, count in sym.SB1_BAG_POCKETS.values():
        assert offset == at
        at += count * sym.ITEM_SLOT_SIZE
    assert at == 0x05F8  # seen1[], the next field


def test_flag_ids():
    sys_flags = 0x800
    badges = [sym.FLAG_BADGE01_GET + index for index in range(sym.NUM_BADGES)]
    assert badges == [sys_flags + offset for offset in (0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27)]  # FLAG_BADGE01_GET..08
    assert (sym.FLAG_SYS_POKEMON_GET, sym.FLAG_SYS_POKEDEX_GET) == (sys_flags + 0x28, sys_flags + 0x29)
    assert (sym.FLAG_GOT_SS_TICKET, sym.FLAG_GOT_HM01) == (0x234, 0x237)


def test_easy_chat_state_offset():
    assert sym.EASY_CHAT_PROMPT_STATE == 0x4  # struct EasyChatScreen, src/easy_chat_2.c


# The adapter reads a ROM through its own revision's table


def make_env(tmp_path: Path, revision: int) -> tuple[FireRedEnv, FakeGBA]:
    fake = FakeGBA(Path("unused.gba"), revision=revision)
    config = FireRedConfig(Path("unused.gba"), tmp_path / "start.state", ObservationMode.STRUCTURED)
    return FireRedEnv(config, make_emulator=lambda _: fake), fake


@pytest.mark.parametrize(("revision", "own", "other"), [(0, REV0, REV1), (1, REV1, REV0)])
def test_a_rom_is_read_only_through_its_own_table(tmp_path, revision, own, other):
    env, fake = make_env(tmp_path, revision)

    def put(address: int, value: int) -> None:
        fake.poke(address, struct.pack("<I", value))

    assert env.observe().state["context"] == "overworld"
    put(own.main_callback1, other.cb1_overworld)
    assert env.observe().state["context"] == "busy"
    for table, screen in ((own, "bag"), (other, None)):
        put(own.main_callback2, next(address for address, name in table.cb2_screens.items() if name == "bag"))
        assert env.observe().state.get("screen") == screen

    fake.poke(own.main_flags, bytes([sym.IN_BATTLE_BIT]))
    for table, menus in ((own, ("action", "move")), (other, (None, None))):
        for handlers, menu in zip((table.choose_action, table.choose_move), menus):
            for handler in handlers:
                put(own.controller_func, handler)
                assert env.observe().state["battle"].get("menu") == menu
    for table, context in ((own, "busy"), (other, "battle")):
        for phase in table.battle_data_loading:
            put(own.battle_main_func, phase)
            assert env.observe().state["context"] == context
