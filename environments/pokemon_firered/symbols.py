"""Name -> address tables, one per ROM revision. A table, not logic.

Names follow pret/pokefirered. Struct offsets, flag ids and the other module
constants are the same in revisions 0 and 1. Everything that is an address in
the game (RAM, ROM data, functions, battle scripts) is a field of `Symbols`,
so a ROM can only be read through its own revision's table.

Two separate checks, not to be confused:

- MATCHES PRET. Every address was compared with the symbol maps pret builds,
  `pokefirered.sym` (revision 0) and `pokefirered_rev1.sym` (revision 1), at
  commit 3b401eaf14f193946899eb7c056d5ac02a470126 of its `symbols` branch.
  Struct offsets, flag ids and script offsets were compared with the source at
  ce6406d8c2eaf46d543c8a2606de0c3cb1951982 (master), for both revisions.
  tests/test_firered_symbols.py holds the expected values.
- VERIFIED ON A ROM. `verified` stays False until tests/test_firered_rom.py
  passes against a real ROM of that revision. Matching pret does not flip it.
  Comments below that say "found" or "checked" on the ROM are about revision 0;
  revision 1 has never been run.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Symbols:
    game_code: str
    revision: int
    verified: bool
    # IWRAM pointers to the save blocks; the blocks move, so read through these.
    save_block1_ptr: int
    save_block2_ptr: int
    # EWRAM
    player_party_count: int
    player_party: int
    # Found by searching memory on BPRE rev 0 and checked against walked
    # positions, the bedroom walls, and the stairs warp (see test_firered_rom.py).
    object_events: int  # gObjectEvents, EWRAM
    map_header: int  # gMapHeader, EWRAM
    backup_map_layout: int  # gBackupMapLayout, IWRAM
    main_flags: int  # the gMain byte holding inBattle (bit 1); checked through the rival battle
    battle_mons: int  # gBattleMons, EWRAM; battler 0 is ours, 1 the opponent
    battle_type_flags: int  # gBattleTypeFlags; only meaningful during a battle (it is not cleared after)
    battle_moves: int  # gBattleMoves, ROM; found by matching Tackle's and Growl's records
    move_names: int  # gMoveNames, ROM; found by matching "TACKLE" and "GROWL"
    string_var4: int  # gStringVar4, EWRAM; the message being printed (checked on two dialogues)
    # Found in the rival battle by moving each cursor through every slot:
    action_cursor: int  # gActionSelectionCursor[0]: 0 FIGHT, 1 BAG, 2 POKéMON, 3 RUN (2x2 grid)
    move_cursor: int  # gMoveSelectionCursor[0]: move slots 0-3 (2x2 grid)
    # Found by matching gMapHeader's bytes on Pallet Town and Route 1 against the ROM:
    map_groups: int  # gMapGroups, ROM: map group -> array of MapHeader pointers
    controller_func: int  # gBattlerControllerFuncs[0]: which input handler our battler is in
    battle_text: int  # gDisplayedStringBattle, EWRAM: the last text the battle printed (found by searching for "Wild X appeared!")
    tasks: int  # gTasks, IWRAM: 16 tasks of 0x28 bytes; the game's own menus and prompts each run one
    main_callback2: int  # gMain.callback2: the screen's per-frame callback (the overworld's, or a full-screen menu's)
    easy_chat_screen: int  # sEasyChatScreen, EWRAM: pointer to the word editor's state struct (stale once the editor closes)
    yes_no_cursor: int  # the menu cursor (sMenu's) while a yes/no prompt is up: 0 YES, 1 NO
    main_callback1: int  # gMain.callback1 (the game's main struct sits at 0x030030F0; main_flags is inside it)
    battle_main_func: int  # gBattleMainFunc: the battle's current phase; found by watching it change from the first frame of a battle
    # Found by diffing memory against the screen over the first 2,900 steps of the first-badge play:
    # Not a symbol but a place in the heap: InitOverworldBgs (src/overworld.c) resets the heap, takes three 0x800-byte
    # tilemaps (each behind a 0x10-byte MemBlock header) and then BG0's, whose data so starts at gHeap + 0x1840. The
    # standard text box is at tile (2, 15) (src/new_menu_helpers.c), so its frame's corner is cell (1, 14): + 0x382.
    text_box_tiles: int  # the text box's tile map (u16 cells; the first is the frame's top-left corner)
    text_printer: int  # sTextPrinters[0] (window 0, the field's text box): currentChar pointer, then its fields
    # Picked by diffing memory between overworld, dialogue, and Start-menu states; pret's name matches:
    input_locked: int  # sLockFieldControls: 1 while the player cannot move: text, menus, warps, cutscenes
    # The battle's "Delete a move to make room for X?" prompt; checked by walking it on the ROM (see learn_move_ask below)
    battle_script: int  # gBattlescriptCurrInstr: the battle-script command running now
    battle_yes_no_cursor: int  # gBattleCommunication[CURSOR_POSITION]: 0 YES, 1 NO
    learn_move_state: int  # gBattleScripting.learnMoveState: how far the prompt's command has got
    battle_struct: int  # gBattleStruct, pointer; its expGetterMonId says whose move list it is
    move_to_learn: int  # gMoveToLearn, u16
    move_list_cursor: int  # sMoveSelectionCursorPos: the known moves 0-3, then the new one
    palette_fade: int  # gPaletteFade
    # The same prompt in the party menu (a TM); see party_learn_ask below
    party_menu_internal: int  # sPartyMenuInternal, pointer: the task it opens with, then the callback it closes to
    party_menu_slot: int  # gPartyMenu.slotId: the party screen's cursor
    party_menu_move: int  # gPartyMenu.data1, u16: the move being taught
    summary_screen: int  # sMonSummaryScreen, pointer; 0 while no summary screen (the move list is one) is open
    # Switching in a battle; checked by walking every screen of it on the ROM (see use_next_ask below)
    battler_party_indexes: int  # gBattlerPartyIndexes, u16[4]: the party slot our battler came from
    party_menu_action: int  # gPartyMenu.action: what the screen was opened for
    # Code and battle-script addresses: what the pointers above hold in each state. A function's is its symbol + 1 (Thumb).
    # Values of controller_func: HandleInputChooseAction and (OakOldMan)HandleInputChooseMove. The first battle (the
    # rival's, in the lab) runs the tutorial controller, battle_controller_oak_old_man.c; every later battle runs the
    # ordinary battle_controller_player.c. Each pair was found by pressing a direction in a state and seeing the action
    # (or move) cursor move only under that handler.
    choose_action: frozenset[int]
    choose_move: frozenset[int]
    # A move learned in battle with four already known (BattleScript_AskToLearnMove in pret/pokefirered
    # data/battle_scripts_1.s). The script asks "Delete a move to make room for X?" (yesnoboxlearnmove, + 0x11):
    # YES opens the move list, and NO, or the new move picked from the list, goes on to "Stop learning X?"
    # (yesnoboxstoplearningmove, + 0x20). Both addresses were read from battle_script with each prompt up.
    # Between them the script only prints the second question.
    learn_move_ask: int
    learn_move_stop: int
    cb2_move_list: int  # CB2_RunPokemonSummaryScreen: main_callback2 while the move list is open
    task_move_list: int  # Task_InputHandler_SelectOrForgetMove: its one task
    task_evolution: int  # Task_EvolutionScene; see TASK_DATA below
    # The party menu's version, after a TM is used on a Pokemon with four moves: one task per step, found by walking the prompt
    # on the ROM frame by frame. The question and the line before the list are text that waits for a press. Between the party
    # menu and the list neither has a task, so the callbacks they hand over with tell this list from an ordinary summary screen.
    party_learn_ask: int  # Task_HandleReplaceMoveYesNoInput: a yes/no box
    party_learn_stop: int  # Task_HandleStopLearningMoveYesNoInput: the other one
    # Task_ReplaceMoveYesNo, Task_ShowSummaryScreenToForgetMove, Task_StopLearningMoveYesNo: the text up to
    # "Should a move be deleted?", "Which move?", "Stop trying?"
    party_learn_texts: frozenset[int]
    party_learn_return: int  # Task_ReturnToPartyMenuWhileLearningMove: the party menu fading back in after the list
    cb2_party_learn_to_list: int  # CB2_ShowSummaryScreenToForgetMove
    cb2_party_learn_from_list: int  # CB2_ReturnToPartyMenuWhileLearningMove
    task_party_menu_close: int  # Task_ClosePartyMenuAndSetCB2
    cb2_party_menu_open: int  # CB2_InitPartyMenu
    # A switch in battle (pret/pokefirered data/battle_scripts_1.s and src/party_menu.c). Two yes/no boxes lead to the party
    # screen: "Use next POKéMON?" after a faint in a wild battle (BattleScript_HandleFaintedMon + 0x35), and "Will X change
    # POKéMON?" when a trainer sends out the next one (BattleScript_FaintedMonTryChoose + 0x69). Both addresses were read
    # from battle_script with each box up; the byte before battle_yes_no_cursor is 1 then (YES_NO_BOX_OPEN).
    # After a faint in a trainer battle the party screen opens by itself, and cancel does nothing on it.
    use_next_ask: int
    will_change_ask: int
    cb2_party_screen: int  # CB2_UpdatePartyMenu
    task_choose_member: int  # Task_HandleChooseMonInput: the party screen waits for a member, or its CANCEL (cursor 7)
    task_member_menu: int  # Task_HandleSelectionMenuInput: SHIFT or SEND OUT / SUMMARY / CANCEL, for the member chosen; its cursor is yes_no_cursor
    # Values of battle_main_func during a battle's start, before gBattleMons holds this battle's Pokémon (its opponent
    # block still shows the last battle's): BeginBattleIntroDummy, BeginBattleIntro, BattleIntroGetMonsData,
    # BattleIntroPrepareBackgroundSlide, BattleIntroDrawTrainersOrMonsSprites. Seen unchanged at the start of a wild
    # battle, a trainer battle, the gym leader's and the rival's; the next phase (BattleIntroDrawPartySummaryScreens)
    # is the first with the data loaded.
    battle_data_loading: frozenset[int]
    # CB1_Overworld: main_callback1 while the map is stable. It is 0 while a warp tears the old map down and loads the
    # new one (about ten frames, during which the map id is new but the player object and the object list are still the
    # old map's).
    cb1_overworld: int
    task_yes_no: int  # Task_YesNoMenu_HandleInput: a yes/no prompt waiting on a choice
    # Task_ShopMenu: the mart clerk's BUY / SELL / SEE YA! menu, under both "May I help you?" and "Is there anything else
    # I can do?" (the Viridian mart, replayed from the first-badge Opus run). Its cursor is sMenu's, the yes/no cursor's
    # byte; the byte two after it is the last slot (2). SEE YA! and cancel both leave.
    task_shop_menu: int
    task_start_menu: int  # Task_StartMenuHandleInput
    # The Easy Chat word editor (pret/pokefirered src/easy_chat_2.c, the profile screen the first-badge run stalled in).
    # DoEasyChatScreen sets gMain.callback2 to CB2_EasyChatScreen and runs Task_InitEasyChat, which hands over to
    # Task_RunEasyChat once the screen is drawn. Both addresses were read from the running game on a state inside the
    # editor, then matched to the source.
    cb2_easy_chat: int
    task_easy_chat: int
    # main_callback2 while a full-screen menu is open (the overworld's is CB2_Overworld): CB2_BuyMenu, CB2_NamingScreen,
    # CB2_UpdatePartyMenu, CB2_BagMenuRun, CB2_TrainerCard, CB2_InitTrainerCard, CB2_InitOptionMenu. The trainer card's
    # two are its steady state and its opening.
    cb2_screens: Mapping[int, str]


# Offsets inside SaveBlock1 (include/global.h).
SB1_POS_X = 0x0000  # s16
SB1_POS_Y = 0x0002  # s16
SB1_MAP_GROUP = 0x0004  # s8, inside `location`
SB1_MAP_NUM = 0x0005  # s8
SB1_FLAGS = 0x0EE0  # u8[]
# The bag pockets sit early in SaveBlock1: key items at 0x03B8, 30 slots of
# struct ItemSlot {u16 itemId; u16 quantity} (4 bytes each; the ball pocket follows at 0x0430).
SB1_KEY_ITEMS = 0x03B8
ITEM_SLOT_SIZE = 4
KEY_ITEM_SLOTS = 30  # BAG_KEYITEMS_COUNT

# Flag ids (include/constants/flags.h).
FLAG_BADGE01_GET = 0x820
NUM_BADGES = 8
FLAG_SYS_POKEMON_GET = 0x828  # set when Oak hands over the starter (the Start menu's POKéMON option appears)
FLAG_SYS_POKEDEX_GET = 0x829  # set when Oak takes the parcel and hands over the Pokédex
# The snapshot's `events` (environments/roles.py): progress the game records in its flags, by our ids. Both flags
# from pret/pokefirered include/constants/flags.h:1374-1375 (SYS_FLAGS 0x800 + 0x28, + 0x29). The Pokédex flag is
# set in PalletTown_ProfessorOaksLab_EventScript_ReceiveDexScene (data/maps/PalletTown_ProfessorOaksLab/scripts.inc:656),
# the same script that takes the parcel at line 606, so it marks the parcel delivered (pret master ce6406d).
# The other two were read from the ROM's own scripts, each setting its flag right after it hands the item over:
# Bill's in his cottage (map 30.0), and the captain's in his office on the S.S. Anne (map 1.11).
FLAG_GOT_SS_TICKET = 0x234
FLAG_GOT_HM01 = 0x237
SNAPSHOT_EVENTS = {
    "got_starter": FLAG_SYS_POKEMON_GET,
    "parcel_delivered": FLAG_SYS_POKEDEX_GET,
    "got_ss_ticket": FLAG_GOT_SS_TICKET,
    "got_hm_cut": FLAG_GOT_HM01,
}

# struct Pokemon is 100 bytes; these fields sit outside the encrypted part.
PARTY_SIZE = 6
MON_SIZE = 100
MON_FLAGS, MON_IS_EGG = 0x13, 0x04  # u8 and its egg bit
MON_LEVEL = 0x54  # u8
MON_HP = 0x56  # u16
MON_MAX_HP = 0x58  # u16
# The 48 bytes at 0x20 are encrypted: each u32 word XORed with personality ^ otId, holding four
# 12-byte substructs (growth, attacks, EVs, misc) whose slot order is personality % 24.
MON_PERSONALITY = 0x00  # u32
MON_OT_ID = 0x04  # u32
MON_ENCRYPTED = 0x20
MON_ENCRYPTED_SIZE = 48
SUBSTRUCT_GROWTH, SUBSTRUCT_ATTACKS, SUBSTRUCT_EVS, SUBSTRUCT_MISC = 0, 1, 2, 3
SUBSTRUCT_ORDER_KEYS = (SUBSTRUCT_GROWTH, SUBSTRUCT_ATTACKS, SUBSTRUCT_EVS, SUBSTRUCT_MISC)
# personality % 24 -> which substruct sits at each of the four places. (pret/pokefirered's SUBSTRUCT_CASE lists the
# other direction, the place of each substruct.) All 24 were checked against the moves the game loads into a battle.
SUBSTRUCT_ORDERS = (
    (0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3), (0, 2, 3, 1), (0, 3, 1, 2), (0, 3, 2, 1),
    (1, 0, 2, 3), (1, 0, 3, 2), (1, 2, 0, 3), (1, 2, 3, 0), (1, 3, 0, 2), (1, 3, 2, 0),
    (2, 0, 1, 3), (2, 0, 3, 1), (2, 1, 0, 3), (2, 1, 3, 0), (2, 3, 0, 1), (2, 3, 1, 0),
    (3, 0, 1, 2), (3, 0, 2, 1), (3, 1, 0, 2), (3, 1, 2, 0), (3, 2, 0, 1), (3, 2, 1, 0),
)
GROWTH_SPECIES = 0x0  # u16 within the growth substruct
ATTACKS_MOVES = 0x0  # u16[4] within the attacks substruct
ATTACKS_PP = 0x8  # u8[4]

# struct ObjectEvent (0x24 bytes): flags u32 (bit 0 active), graphicsId u8 at 0x5,
# localId u8 at 0x8 (0xFF is the player), currentCoords s16 x/y at 0x10,
# facingDirection in the low nibble at 0x18 (1 south, 2 north, 3 west, 4 east).
OBJECT_EVENT_COUNT = 16
OBJECT_EVENT_SIZE = 0x24
OBJ_GRAPHICS = 0x05
OBJ_LOCAL_ID = 0x08
OBJ_COORDS = 0x10
OBJ_FACING = 0x18
PLAYER_LOCAL_ID = 0xFF
FACING = {1: "DOWN", 2: "UP", 3: "LEFT", 4: "RIGHT"}
ITEM_BALL_GRAPHICS = 92  # the item-ball sprite; checked on the starter ball in Oak's lab

IN_BATTLE_BIT = 0x02
BATTLE_TYPE_DOUBLE, BATTLE_TYPE_TRAINER = 0x01, 0x08

# struct BattlePokemon (0x58 bytes; pret include/pokemon.h, same field order as the
# offsets below found by searching memory, so they corroborate each other)
BATTLER_SIZE = 0x58
BM_SPECIES = 0x00  # u16
BM_MOVES = 0x0C  # u16[4]
BM_ABILITY = 0x20  # u8
BM_TYPE1 = 0x21  # u8, the battler's current types (set when it enters battle)
BM_TYPE2 = 0x22  # u8, same as type1 when single-typed
BM_PP = 0x24  # u8[4]
BM_HP = 0x28  # u16
BM_LEVEL = 0x2A  # u8
BM_MAX_HP = 0x2C  # u16
BM_STATUS1 = 0x4C  # u32: sleep turns in bits 0-2, poison 3, burn 4, freeze 5, paralysis 6, toxic 7
BM_STATUS2 = 0x50  # u32
# What keeps a battler in the fight: being wrapped (bits 13-15) or held by a move like Mean Look (bit 26), and the
# opponent's ability. With each one set on the ROM, the party screen opened with PARTY_CANT_SWITCH or PARTY_ABILITY_HOLDS.
STATUS2_HOLDS = 0x0400E000
ABILITY_SHADOW_TAG, ABILITY_LEVITATE, ABILITY_MAGNET_PULL, ABILITY_ARENA_TRAP = 23, 26, 42, 71
TYPE_FLYING, TYPE_STEEL = 2, 8
# struct BattleMove (12 bytes): effect, power, type, accuracy, pp, ...
MOVE_SIZE = 12
MOVE_POWER = 1
MOVE_TYPE = 2
MOVE_PP = 4
STRUGGLE_POWER = 50
MOVE_NAME_SIZE = 13
# SaveBlock1's bag pockets (pret include/global.h): struct ItemSlot { u16 itemId; u16 quantity; },
# 4 bytes per slot; each pocket ends where the next begins. ITEM_SLOT_SIZE and SB1_KEY_ITEMS are
# defined above with the other SaveBlock1 offsets; this is the one bag-pocket table. The quantity is
# stored XORed with the low half of SaveBlock2's encryption key, which the game changes as it runs.
SB2_ENCRYPTION_KEY = 0x0F20  # u32
SB1_BAG_POCKETS = {  # name -> (offset, slot count)
    "items": (0x0310, (SB1_KEY_ITEMS - 0x0310) // ITEM_SLOT_SIZE),
    "key_items": (SB1_KEY_ITEMS, (0x0430 - SB1_KEY_ITEMS) // ITEM_SLOT_SIZE),
    "poke_balls": (0x0430, (0x0464 - 0x0430) // ITEM_SLOT_SIZE),
    "tmhm": (0x0464, (0x054C - 0x0464) // ITEM_SLOT_SIZE),
    "berries": (0x054C, (0x05F8 - 0x054C) // ITEM_SLOT_SIZE),
}
# status1 bits (pret include/constants/battle_status.h)
STATUS1_SLEEP = 0x07
STATUS1_POISON = 0x08
STATUS1_BURN = 0x10
STATUS1_FREEZE = 0x20
STATUS1_PARALYSIS = 0x40
STATUS1_TOXIC = 0x80
MESSAGE_MAX = 1000
# In a battle the message window is window 0, so its text printer is sTextPrinters[0] (`text_printer`).
# Its `active` byte (offset 0x1B) is 1 while a message is on the window, and `state` (0x1C) is where
# RenderText is: 0 printing, 1/2/3 waiting for A or B at a prompt (the down arrow blinks), 5 a wait for a sound (pret: RENDER_STATE_WAIT_SE).
# Found by branch-testing replayed battles: at 1/2/3 A moves the printer on and WAIT never does,
# at 0 and 5 neither is needed, and the controller's handler (and the string's last character) say nothing.
PRINTER_ACTIVE = 0x1B
PRINTER_WAIT_STATES = frozenset({1, 2, 3})
BATTLE_PRINTER = 0
# Oak's comments in the first rival battle print in their own window, over the message window (B_WIN_OAK_OLD_MAN in
# pret/pokefirered include/constants/battle.h). Its printer, at 0x02020394, was read waiting at two of his prompts.
OAK_PRINTER = 24
BATTLE_TEXT_MAX = 300
LEARN_MOVE_BOX_OPEN = 1  # learn_move_state while the yes/no box takes input
MOVE_LIST_NEW = 4  # the new move's row, under the four known ones
BATTLE_STRUCT_EXP_GETTER = 0x10  # u8, a party slot; the offset yesnoboxlearnmove itself loads before it opens the list
# The evolution scene (task_evolution) asks the same, with the battle's cursor byte and move list, but from its own
# task. The task's data (u16s) holds its state, how far the prompt has got, which question is up (the step YES leads to) and the party slot.
TASK_DATA = 0x8  # in a struct Task
EVO_STATE, EVO_LEARN_STATE, EVO_YES_STATE, EVO_PARTY_SLOT = 0, 6, 7, 10
EVO_REPLACE_MOVE = 22  # EVO_STATE once four moves are known and there is a fifth to learn
EVO_LEARN_PRINT, EVO_LEARN_BOX, EVO_LEARN_OPEN_LIST, EVO_LEARN_LIST = 3, 4, 5, 6
EVO_YES_STOPS = 11  # EVO_YES_STATE under "Stop learning X?"; EVO_LEARN_OPEN_LIST under "Delete a move?"
PARTY_MENU_TASK, PARTY_MENU_EXIT = 0x0, 0x4  # in struct PartyMenuInternal
SUMMARY_RETURN = 0x32F8  # the summary screen's savedCallback
PARTY_MENU_PRINTER = 6  # the text printer of the party menu's message window
PRINTER_SIZE = 0x24
YES_NO_BOX_OPEN = 1  # the byte before battle_yes_no_cursor while a switch's yes/no box is up
# Values of party_menu_action. While the screen is open the game keeps the party in the order it shows, the battler first.
PARTY_CHOOSE, PARTY_MUST_CHOOSE, PARTY_CANT_SWITCH, PARTY_USE_ITEM, PARTY_ABILITY_HOLDS = range(5)
PALETTE_FADE_FLAGS, PALETTE_FADE_ACTIVE = 0x7, 0x80  # the game ignores the list's keys until the screen has faded in
# Cut, Fly, Surf, Strength, Flash, Rock Smash, Waterfall, Dive: the list refuses to forget these
HM_MOVES = frozenset({15, 19, 57, 70, 148, 249, 127, 291})
ACTION_FIGHT, ACTION_BAG, ACTION_PARTY, ACTION_RUN = 0, 1, 2, 3
# The cell at text_box_tiles holds the box frame's top-left tile (0xF201) while a box is drawn, and 0 or
# the blank tile (0xE000) after it is cleared. A full-screen menu (the naming screen) can leave the same
# frame tile in that buffer while it shows other layers, so the field's layer must also be the one on screen:
# its BG0 control register has screen base block 31 (the naming screen uses 30).
TEXT_BOX_TOP_LEFT = 0xF201
BG0_CONTROL = 0x04000008
BG_SCREEN_BASE_MASK, FIELD_BG_SCREEN_BASE = 0x1F00, 0x1F00
INPUT_LOCKED = 1

# struct MapHeader: mapLayout ptr at 0x0, events ptr at 0x4.
# struct MapEvents: objectEventCount, warpCount, coordEventCount, bgEventCount (u8),
# then pointers; warps at 0x8. struct WarpEvent (8 bytes): x s16, y s16,
# elevation u8, warpId u8, mapNum u8, mapGroup u8.
MAP_EVENTS = 0x4
MAP_TYPE = 0x17  # u8 in struct MapHeader
# pret MAP_TYPE_*: checked on the house floors (8), Pallet Town (1) and Route 1 (3)
OUTDOOR_MAP_TYPES = {1, 2, 3, 6}  # town, city, route, ocean route
INDOOR_MAP_TYPES = {8, 9}  # indoor, secret base
MAP_CONNECTIONS = 0xC
# struct MapEvents: objectEventCount u8 at 0x0, coordEventCount u8 at 0x2, objects ptr at 0x4, coord events ptr
# at 0xC. struct ObjectEventTemplate (0x18 bytes): localId u8 at 0x0, graphicsId u8 at 0x1, x s16 at 0x4,
# y s16 at 0x6, flagId u16 at 0x14 (the object is gone while that flag is set; 0 for none). struct CoordEvent
# (0x10 bytes): x s16, y s16, then at 0x6 the variable and at 0x8 the value that arms it (an unarmed event does nothing).
EVENTS_OBJECT_COUNT = 0x0
EVENTS_COORD_COUNT = 0x2
EVENTS_OBJECTS = 0x4
EVENTS_COORDS = 0xC
OBJECT_TEMPLATE_SIZE = 0x18
TPL_LOCAL_ID, TPL_GRAPHICS, TPL_COORDS, TPL_FLAG = 0x0, 0x1, 0x4, 0x14
COORD_EVENT_SIZE = 0x10
COORD_VAR, COORD_VALUE = 0x6, 0x8
FIRST_VAR = 0x4000  # a variable id below this is no variable (a weather event, not a trigger)
SB1_VARS = 0x1000  # u16[], indexed by variable id - FIRST_VAR; checked on the second town's guard trigger
# graphics ids of things in the way that are not people (the 28 other ids in the first-badge play's 14 maps were
# people or item balls): 95 is the cut tree (Route 2, where the issue's two "objects" stood; each has a removal
# flag), 94 the PokéDex lying on the lab table
OBSTACLE_GRAPHICS = frozenset({94, 95})
# The game's menus and prompts each run a task in gTasks. Found by diffing the task list with and without them:
TASK_SIZE, TASK_COUNT, TASK_ACTIVE = 0x28, 16, 0x4
SHOP_OPTIONS = ("BUY", "SELL", "SEE YA!")
MENU_LAST_SLOT = 2  # bytes after yes_no_cursor: sMenu.maxCursorPos
# The word editor's prompts are told apart by its own state, not by the yes/no cursor: sMenu keeps its last values after
# a prompt closes, so its bytes read as a prompt long after. The editor's screen struct (struct EasyChatScreen, the
# pointer at easy_chat_screen) has its `state` at EASY_CHAT_PROMPT_STATE: 0 while editing, 1/2/3 in the footer and the
# word pickers, and, measured on the ROM by diffing the editor against each prompt: 4 with "Quit editing?" up (B) and 6
# with "Your profile is as shown. Okay?" up (START). Both are yes/no with YES at slot 0.
# Before adapter 21 this was read as 0x14 past the pointer at 0x02003204. That word is no symbol: it is the `next` field
# (+ 0xC) of the heap block before the struct's, so it holds the struct's MemBlock header, 0x10 bytes before the struct.
# Same byte, but only while the heap has the layout it was found in.
EASY_CHAT_PROMPT_STATE = 0x04
EASY_CHAT_QUIT_STATE = 4
EASY_CHAT_CONFIRM_STATE = 6
# struct MapLayout: width s32, height s32, border ptr, map ptr, primaryTileset ptr at 0x10, secondaryTileset ptr
# at 0x14. struct Tileset: metatileAttributes ptr at 0x14, one u32 per metatile; bits 0-8 are the metatile's
# behaviour. The primary tileset holds metatile ids 0 to 0x27F, the secondary the rest.
MAP_LAYOUT = 0x0
LAYOUT_PRIMARY_TILESET = 0x10
TILESET_ATTRIBUTES = 0x14
PRIMARY_METATILES = 0x280
METATILE_ID_MASK = 0x3FF
BEHAVIOR_MASK = 0x1FF
# A warp event fires only from a tile whose behaviour is a warp one. Every real warp in 14 maps of the
# first-badge play (doors, house and gate exits, stairs) sat on 0x60-0x6F, and every event that never fired
# sat on a plain tile (behaviour 0), next to the real one.
WARP_BEHAVIORS = range(0x60, 0x70)
# The key that fires a directional warp while the player stands on it (the arrow warps 0x62-0x65 and the two
# stair behaviours seen: 0x6C goes right, 0x6F left; checked by standing on the tile and pressing each key).
# Doors (0x60, 0x69) fire on walking onto them, so they have none.
WARP_PRESS = {0x62: "RIGHT", 0x63: "LEFT", 0x64: "UP", 0x65: "DOWN", 0x6C: "RIGHT", 0x6F: "LEFT"}
# struct MapConnections: count s32, connections ptr. struct MapConnection (12 bytes):
# direction u8 (1 south, 2 north, 3 west, 4 east), offset s32 at 0x4, mapGroup u8 at 0x8, mapNum u8 at 0x9.
CONNECTION_SIZE = 12
CONNECTION_SIDES = {1: "south", 2: "north", 3: "west", 4: "east"}
EVENTS_WARP_COUNT = 0x1
EVENTS_WARPS = 0x8
WARP_SIZE = 8

# struct BackupMapLayout: width s32, height s32, map u16*. Each u16 is
# metatile (bits 0-9), collision (bits 10-11), elevation (bits 12-15).
# The layout carries a 7-tile border on the left, top and bottom (MAP_OFFSET) and 8 tiles on the right.
MAP_OFFSET = 7
MAP_OFFSET_RIGHT = 8
COLLISION_SHIFT = 10
COLLISION_MASK = 0x3


# pokefirered.sym, at the commit cited at the top.
BPRE_REV0 = Symbols(
    game_code="BPRE",
    revision=0,
    verified=False,
    save_block1_ptr=0x03005008,
    save_block2_ptr=0x0300500C,
    player_party_count=0x02024029,
    player_party=0x02024284,
    object_events=0x02036E38,
    map_header=0x02036DFC,
    map_groups=0x083526A8,
    backup_map_layout=0x03005040,
    main_flags=0x03003529,
    battle_mons=0x02023BE4,
    battle_type_flags=0x02022B4C,
    battle_moves=0x08250C04,
    move_names=0x08247094,
    string_var4=0x02021D18,
    action_cursor=0x02023FF8,
    move_cursor=0x02023FFC,
    controller_func=0x03004FE0,
    battle_text=0x0202298C,
    tasks=0x03005090,
    main_callback2=0x030030F4,
    easy_chat_screen=0x0203ACE8,
    yes_no_cursor=0x0203ADE6,
    main_callback1=0x030030F0,
    battle_main_func=0x03004F84,
    text_box_tiles=0x02001BC2,
    text_printer=0x02020034,
    input_locked=0x03000F9C,
    battle_script=0x02023D74,
    battle_yes_no_cursor=0x02023E83,
    learn_move_state=0x02023FE3,
    battle_struct=0x02023FE8,
    move_to_learn=0x02024022,
    move_list_cursor=0x0203B16D,
    palette_fade=0x02037AB8,
    party_menu_internal=0x0203B09C,
    party_menu_slot=0x0203B0A9,
    party_menu_move=0x0203B0AE,
    summary_screen=0x0203B140,
    battler_party_indexes=0x02023BCE,
    party_menu_action=0x0203B0AB,
    choose_action=frozenset({0x080E763D, 0x0802E439}),
    choose_move=frozenset({0x080E7989, 0x0802EA11}),
    learn_move_ask=0x081D8A2C,
    learn_move_stop=0x081D8A3B,
    cb2_move_list=0x08137EE9,
    task_move_list=0x081393D5,
    task_evolution=0x080CE8DD,
    party_learn_ask=0x08125DBD,
    party_learn_stop=0x08126171,
    party_learn_texts=frozenset({0x08125D89, 0x08125E1D, 0x0812613D}),
    party_learn_return=0x08125F15,
    cb2_party_learn_to_list=0x08125E4D,
    cb2_party_learn_from_list=0x08125E85,
    task_party_menu_close=0x0811FAB5,
    cb2_party_menu_open=0x0811EBD1,
    use_next_ask=0x081D86D2,
    will_change_ask=0x081D874F,
    cb2_party_screen=0x0811EBA1,
    task_choose_member=0x0811FB29,
    task_member_menu=0x08122C5D,
    battle_data_loading=frozenset({0x080123BD, 0x080123C1, 0x08012FAD, 0x08013021, 0x08013071}),
    cb1_overworld=0x08056535,
    task_yes_no=0x0809CE55,
    task_shop_menu=0x0809AC11,
    task_start_menu=0x0806F1F1,
    cb2_easy_chat=0x080FEC0D,
    task_easy_chat=0x080FEC91,
    cb2_screens={0x0809ADE5: "shop buy list", 0x0809FB71: "naming screen", 0x0811EBA1: "party screen", 0x08107EE1: "bag", 0x08089071: "trainer card", 0x080895B9: "trainer card", 0x0808835D: "options"},
)

# pokefirered_rev1.sym, at the same commit. Every RAM address in the table is the same as in revision 0, and every ROM
# address differs, so only the ROM ones are listed. text_box_tiles is not a symbol; it is the same because none of the
# source its place in the heap depends on (see the field) is conditional on the revision.
BPRE_REV1 = replace(
    BPRE_REV0,
    revision=1,
    verified=False,
    battle_moves=0x08250C74,
    move_names=0x08247104,
    map_groups=0x08352718,
    choose_action=frozenset({0x080E7651, 0x0802E44D}),
    choose_move=frozenset({0x080E799D, 0x0802EA25}),
    learn_move_ask=0x081D8A9C,
    learn_move_stop=0x081D8AAB,
    cb2_move_list=0x08137F61,
    task_move_list=0x0813944D,
    task_evolution=0x080CE8F1,
    party_learn_ask=0x08125E35,
    party_learn_stop=0x081261E9,
    party_learn_texts=frozenset({0x08125E01, 0x08125E95, 0x081261B5}),
    party_learn_return=0x08125F8D,
    cb2_party_learn_to_list=0x08125EC5,
    cb2_party_learn_from_list=0x08125EFD,
    task_party_menu_close=0x0811FB2D,
    cb2_party_menu_open=0x0811EC49,
    use_next_ask=0x081D8742,
    will_change_ask=0x081D87BF,
    cb2_party_screen=0x0811EC19,
    task_choose_member=0x0811FBA1,
    task_member_menu=0x08122CD5,
    battle_data_loading=frozenset({0x080123D1, 0x080123D5, 0x08012FC1, 0x08013035, 0x08013085}),
    cb1_overworld=0x08056549,
    task_yes_no=0x0809CE69,
    task_shop_menu=0x0809AC25,
    task_start_menu=0x0806F205,
    cb2_easy_chat=0x080FEC85,
    task_easy_chat=0x080FED09,
    cb2_screens={0x0809ADF9: "shop buy list", 0x0809FB85: "naming screen", 0x0811EC19: "party screen", 0x08107F59: "bag", 0x08089085: "trainer card", 0x080895CD: "trainer card", 0x08088371: "options"},
)

TABLES: dict[tuple[str, int], Symbols] = {(table.game_code, table.revision): table for table in (BPRE_REV0, BPRE_REV1)}


def lookup(game_code: str, revision: int) -> Symbols:
    try:
        return TABLES[(game_code, revision)]
    except KeyError:
        raise LookupError(
            f"no symbol table for {game_code} revision {revision}; "
            "resolve one from pret/pokefirered before using structured mode"
        ) from None
