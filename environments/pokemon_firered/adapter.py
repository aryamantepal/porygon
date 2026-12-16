"""Pokémon FireRed as an `Environment`. The only code that knows the game."""

from __future__ import annotations

import json
import struct
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from environments.protocol import Action, Observation, ObservationMode, Press, Progress, StepResult
from environments.pokemon_firered import ram_state, symbols as sym
from environments.pokemon_firered.battle_state import BattleDecoder, effectiveness, species_name, type_name
from environments.pokemon_firered.buttons import Button
from environments.pokemon_firered.text import decode, on_screen
from environments.pokemon_firered.emulator import Emulator, MgbaEmulator, rom_identity


WAIT = "WAIT"  # no button: let the game run for one tap's worth of frames

# Which snapshot the adapter produces. Bump it with every change to what `observe()` reports,
# what `get_progress()` returns, or what a step does, and record it with each run, so results
# from before and after can be told apart.
ADAPTER_VERSION = 21  # 21 adds party levels, Pokédex counts and the scorer-only events to get_progress(), and the `events` switch; 20 reads input_ready from Oak's tutorial text box too; 19 drops the extra column on the right of every map; 17 was the ticket and Cut flags alone; 14 to 17 on main are the learn-move prompt, switching and the bag counts


@dataclass(frozen=True)
class FireRedConfig:
    rom_path: Path
    initial_state: Path  # a file written by `FireRedEnv.save`, under saves/
    mode: ObservationMode
    hold_frames: int = 8  # frames a tap holds the button
    release_frames: int = 16  # frames after release, so the game reads the input
    door_kinds: bool = False  # add leads_to_kind ("outdoors" | "indoors" | "other") to each door
    item_notes: bool = False  # add note "looks like a ball" to each item: the sprite is all the adapter knows about it
    # The snapshot's `events` name quest steps and say whether they are done. Off leaves them out of what the
    # player sees, for a run whose milestones are hidden; `get_progress()` reports them either way.
    events: bool = True
    # Off by default: a press is one tap, whatever the game is doing. On, a press made in a battle that
    # is not taking input yet first lets the game run until it does (at most `max_input_wait_frames`),
    # so a tap is not lost to a menu still drawing. Those frames are in `frames_advanced` and in
    # `StepResult.info["input_wait_frames"]`.
    wait_for_input: bool = False
    max_input_wait_frames: int = 600


class FireRedEnv:
    def __init__(
        self,
        config: FireRedConfig,
        make_emulator: Callable[[Path], Emulator] = MgbaEmulator,
    ) -> None:
        self.config = config
        self._emulator = make_emulator(config.rom_path)
        self._identity = rom_identity(self._emulator)
        self._symbols = sym.lookup(*self._identity)

    # Environment

    def reset(self) -> Observation:
        self.load(self.config.initial_state)
        self._emulator.set_keys(0)
        return self.observe()

    def observe(self) -> Observation:
        mode = self.config.mode
        return Observation(
            mode=mode,
            frame_count=self._emulator.frame_count,
            frame=self._emulator.screen() if mode.has_frame else None,
            state=self._state() if mode.has_state else None,
        )

    def step(self, action: Action) -> StepResult:
        """Hold one button (or none, for WAIT), release, and observe once at the end."""
        mask = self._mask(action)
        hold = action.hold_frames if action.hold_frames is not None else self.config.hold_frames
        if hold < 1:
            raise ValueError("hold_frames must be at least 1")

        started = time.perf_counter()
        waited = self._wait_for_input() if self.config.wait_for_input and mask else 0
        self._emulator.set_keys(mask)
        self._advance(hold)
        self._emulator.set_keys(0)
        self._advance(self.config.release_frames)
        observation = self.observe()
        return StepResult(
            observation=observation,
            action=action,
            frames_advanced=waited + hold + self.config.release_frames,
            wall_seconds=time.perf_counter() - started,
            info={"input_wait_frames": waited} if self.config.wait_for_input else {},
        )

    def get_progress(self) -> Progress:
        location = self._location()
        badges = self._badges()
        return {
            "map": [location["map_group"], location["map_num"]],
            "x": location["x"],
            "y": location["y"],
            "badges": badges,
            "badge_count": sum(badges),
            "party_count": min(self._read_u8(self._symbols.player_party_count), sym.PARTY_SIZE),
            "party_levels": [mon["level"] for mon in self._party()],
            "pokedex_seen": self._dex_count(sym.SB2_DEX_SEEN),
            "pokedex_caught": self._dex_count(sym.SB2_DEX_OWNED),
            "events": {**self._events(), **self._scored_events()},
        }

    def legal_actions(self) -> Sequence[Action]:
        return [Press(button.name) for button in Button] + [Press(WAIT)]

    def ram_state(self) -> dict[str, Any]:
        """The deterministic RAM snapshot (ram_state.py): map, position, badges, party, key items, events."""
        return ram_state.extract(self._emulator, self._symbols).to_dict()

    # Adapter operations, not called by agents

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self._emulator.save_state())
        game_code, revision = self._identity
        _meta_path(path).write_text(json.dumps({"game_code": game_code, "revision": revision}))

    # Internals

    def load(self, path: Path) -> None:
        meta = json.loads(_meta_path(path).read_text())
        saved = (meta["game_code"], meta["revision"])
        if saved != self._identity:
            raise ValueError(f"{path} was saved under {saved}, but the running ROM is {self._identity}")
        self._emulator.load_state(path.read_bytes())

    def _wait_for_input(self) -> int:
        """Run frames until an open battle takes input, or the cap; returns the frames run."""
        waited = 0
        while waited < self.config.max_input_wait_frames and self._in_battle() and not self._battle_input_ready():
            self._emulator.run_frame()
            waited += 1
        return waited

    def _in_battle(self) -> bool:
        return bool(self._read_u8(self._symbols.main_flags) & sym.IN_BATTLE_BIT)

    def _advance(self, frames: int) -> None:
        for _ in range(frames):
            self._emulator.run_frame()

    def _mask(self, action: Action) -> int:
        if isinstance(action, Press) and action.key == WAIT:
            return 0
        if not isinstance(action, Press) or action.key not in Button.__members__:
            raise ValueError(f"not a FireRed action: {action!r}")
        return Button[action.key].mask

    def _state(self) -> dict[str, Any]:
        events = {"events": self._events()} if self.config.events else {}
        return {**self._location(), "badges": self._badges(), "party": self._party(), "inventory": self._inventory(), **events, **self._roles()}

    def _events(self) -> dict[str, bool]:
        """Progress the game records in its own flags (symbols.SNAPSHOT_EVENTS), read from SaveBlock1."""
        return {name: self._flag(flag) for name, flag in sym.SNAPSHOT_EVENTS.items()}

    def _scored_events(self) -> dict[str, bool]:
        """Progress reported by `get_progress()` only, never in a snapshot."""
        return {
            "parcel_fetched": self._holds_key_item(sym.ITEM_OAKS_PARCEL) or self._flag(sym.FLAG_SYS_POKEDEX_GET),
            "elite_four_beaten": all(self._flag(flag) for flag in sym.FLAGS_DEFEATED_ELITE_FOUR),
            "champion": self._flag(sym.FLAG_SYS_GAME_CLEAR),
        }

    def _holds_key_item(self, item_id: int) -> bool:
        raw = self._emulator.read(self._save_block1() + sym.SB1_KEY_ITEMS, sym.KEY_ITEM_SLOTS * sym.ITEM_SLOT_SIZE)
        return any(held == item_id for held, _quantity in struct.iter_unpack("<HH", raw))

    def _dex_count(self, offset: int) -> int:
        """How many species one of the Pokédex's bit arrays marks."""
        raw = self._emulator.read(self._read_u32(self._symbols.save_block2_ptr) + offset, sym.DEX_FLAG_BYTES)
        return int.from_bytes(raw, "little").bit_count()

    def _inventory(self) -> dict[str, Any]:
        """The bag's pockets from SaveBlock1: each a list of {"id", "name", "count"}."""
        return BattleDecoder(self._emulator.read, self._symbols).inventory(self._save_block1(), self._read_u32(self._symbols.save_block2_ptr))

    def _roles(self) -> dict[str, Any]:
        """Role-snapshot fields (environments/roles.py): what a harness can plan and walk with.

        `context` covers battle, dialogue, busy (input locked: warps,
        cutscenes, menus), and overworld. In battle, `battle` describes our
        active Pokémon (species, level, HP, HP%, status, types), its moves
        (power, PP left, type, and the effectiveness hint against the opponent),
        and the opponent. `options` lists what the action or move menu offers
        while it takes input, including `bag` for items; `menu` and `cursor` name
        the open menu and its cursor slot; `message` is the battle's text;
        `input_ready` is whether a press changes the game now. `inventory` lists
        the bag's pockets. A battle whose Pokémon are not loaded yet is `busy`,
        not a battle showing the last one's.
        """
        location = self._location()
        objects = self._object_events()
        player = next((o for o in objects if o["local_id"] == sym.PLAYER_LOCAL_ID), None)
        grid = self._grid()
        places = []
        for index, (x, y, group, num) in enumerate(self._warps()):
            behavior = self._metatile_behavior(x, y)
            if behavior not in sym.WARP_BEHAVIORS:
                continue  # the game warps only from a tile whose own behaviour is a warp one
            place = {"id": f"door_{index}", "role": "door", "position": [x, y], "leads_to": f"{group}.{num}"}
            if behavior in sym.WARP_PRESS:
                place["press"] = sym.WARP_PRESS[behavior]
            places.append(place)
        for side, (group, num) in self._connections():
            tile = _edge_tile(grid, side)
            if tile is not None:  # an edge you cannot walk onto (water) is left out
                places.append({"id": f"exit_{side}", "role": "door", "position": list(tile), "leads_to": f"{group}.{num}"})
        if self.config.door_kinds:
            for place in places:
                group, num = (int(part) for part in place["leads_to"].split("."))
                place["leads_to_kind"] = self._map_kind(group, num)
        loaded = {obj["local_id"] for obj in objects}
        # the game keeps only the objects near the camera loaded; the map header lists them all
        far = [obj for obj in self._header_objects() if obj["local_id"] not in loaded]
        for obj in [*objects, *far]:
            if obj["local_id"] == sym.PLAYER_LOCAL_ID:
                continue
            role = _object_role(obj["graphics"])
            place = {"id": f"{role}_{obj['local_id']}", "role": role, "position": obj["position"]}
            if role == "item" and self.config.item_notes:
                place["note"] = "looks like a ball"
            places.append(place)
            x, y = obj["position"]
            if 0 <= y < len(grid) and 0 <= x < len(grid[y]):
                grid[y] = grid[y][:x] + "#" + grid[y][x + 1 :]
        for index, (x, y) in enumerate(self._triggers()):
            places.append({"id": f"trigger_{index}", "role": "trigger", "position": [x, y]})
        context = self._context()
        roles = {"battle": self._battle()} if context == "battle" else {}
        if context == "busy" and not self._in_battle() and (learn := self._learn_move()) is not None:
            context, roles = "menu", {"learn_move": learn}
        if context == "dialogue":
            roles["dialogue"] = self._dialogue()
        elif context == "menu" and "learn_move" not in roles:
            roles["menu"] = self._menu()
        elif context == "busy" and (screen := self._screen()):
            roles["screen"] = screen
        return {
            **roles,
            "context": context,
            "map": f"{location['map_group']}.{location['map_num']}",
            "position": player["position"] if player else [location["x"], location["y"]],
            "facing": player["facing"] if player else None,
            "grid": grid,
            "walkable": ".",
            "places": places,
            "controls": {"up": "UP", "down": "DOWN", "left": "LEFT", "right": "RIGHT", "confirm": "A", "cancel": "B", "wait": WAIT},
        }

    def _battle(self) -> dict[str, Any]:
        decoded = BattleDecoder(self._emulator.read, self._symbols).battle()
        ours, foe = decoded["active"], decoded["opponent"]
        moves = [
            {
                "id": move["id"],
                "kind": "attack" if move["power"] else "status",
                "power": move["power"],
                "uses_left": move["pp"],
                "type": move["type"],
                "effectiveness": move["effectiveness"],
                "hint": move["hint"],
            }
            for move in ours["moves"]
        ]
        battler_fields = ("species", "name", "level", "hp", "max_hp", "hp_pct", "status", "type_names")
        trainer = bool(self._read_u32(self._symbols.battle_type_flags) & sym.BATTLE_TYPE_TRAINER)
        battle = {
            "active": {key: ours[key] for key in battler_fields},
            "moves": moves,
            "opponent": {**{key: foe[key] for key in battler_fields}, "catchable": not trainer},
        }
        battle["options"] = self._battle_options(moves, trainer, foe)
        if menu := self._battle_menu():
            battle["menu"], battle["cursor"] = menu
        # the move menu's text box shows the move's details, and the party screen covers it, so there is no message then
        battle["message"] = "" if menu and menu[0] in ("move", "party", "party member") else decode(self._emulator.read(self._symbols.battle_text, sym.BATTLE_TEXT_MAX)).strip()
        battle["input_ready"] = self._battle_input_ready()
        if (learn := self._learn_move()) is not None:
            battle["learn_move"] = learn
        return battle

    def _learn_move(self) -> dict[str, Any] | None:
        """The prompt to forget a move for a new one, from the question to the answer; None when it is not up.

        Each option's `keys` lead from the screen open now towards that answer: onto YES or NO in a yes/no box, onto
        the move in the list, past a text that waits. An answer takes more than one screen, so the keys of the next
        screen finish it. `options` is empty while no screen of the prompt takes input.
        """
        found = self._learn_move_at_evolution() or (self._learn_move_in_battle() if self._in_battle() else self._learn_move_in_party_menu())
        if found is None:
            return None
        slot, move_id, screen, cursor = found
        decoder = BattleDecoder(self._emulator.read, self._symbols)
        known = ram_state.party_moves(self._emulator, self._symbols, slot)
        new = decoder.move(move_id)
        prompt = {"new": {"id": new["id"], "power": new["power"], "type_name": type_name(new["type"]), "uses": new["pp"]}, "options": []}
        if screen is None and self._move_list_ready():
            screen, cursor = "list", self._read_u8(self._symbols.move_list_cursor)
        if screen is None:
            return prompt
        # the row each answer is on: YES or NO to "Delete a move?" and "Stop learning?", and one for each move in the list
        forget, skip = {"ask": ([0] * len(known), 1), "stop": ([1] * len(known), 0), "text": ([0] * len(known), 0), "list": (range(len(known)), sym.MOVE_LIST_NEW)}[screen]
        for (known_id, uses_left), row in zip(known, forget):
            if known_id not in sym.HM_MOVES:
                move = decoder.move(known_id)
                prompt["options"].append({"id": move["id"], "kind": "forget", "power": move["power"], "type_name": type_name(move["type"]), "uses_left": uses_left, "keys": _column_keys(cursor, row) + ["A"]})
        prompt["options"].append({"id": "skip", "kind": "skip", "keys": _column_keys(cursor, skip) + ["A"]})
        return prompt

    # Where the prompt comes up. Each returns (the learner's party slot, the new move, the screen that takes input, its
    # cursor), or None when the prompt is not there. The screen is "ask" ("Delete a move?"), "stop" ("Stop learning?"),
    # "text" (a message that waits for a press), or None while nothing but the move list could take input.

    def _learn_move_in_battle(self) -> tuple[int, int, str | None, int] | None:
        at = self._read_u32(self._symbols.battle_script)
        if not sym.LEARN_MOVE_ASK <= at <= sym.LEARN_MOVE_STOP:
            return None
        box_open = at in (sym.LEARN_MOVE_ASK, sym.LEARN_MOVE_STOP) and self._read_u8(self._symbols.learn_move_state) == sym.LEARN_MOVE_BOX_OPEN
        screen = ("ask" if at == sym.LEARN_MOVE_ASK else "stop") if box_open else None
        slot = self._read_u8(self._read_u32(self._symbols.battle_struct) + sym.BATTLE_STRUCT_EXP_GETTER)
        return slot, self._read_u16(self._symbols.move_to_learn), screen, self._read_u8(self._symbols.battle_yes_no_cursor)

    def _learn_move_at_evolution(self) -> tuple[int, int, str | None, int] | None:
        data = self._tasks().get(sym.TASK_EVOLUTION)
        if data is None or data[sym.EVO_STATE] != sym.EVO_REPLACE_MOVE or not sym.EVO_LEARN_PRINT <= data[sym.EVO_LEARN_STATE] <= sym.EVO_LEARN_LIST:
            return None
        screen = ("stop" if data[sym.EVO_YES_STATE] == sym.EVO_YES_STOPS else "ask") if data[sym.EVO_LEARN_STATE] == sym.EVO_LEARN_BOX else None
        return data[sym.EVO_PARTY_SLOT], self._read_u16(self._symbols.move_to_learn), screen, self._read_u8(self._symbols.battle_yes_no_cursor)

    def _learn_move_in_party_menu(self) -> tuple[int, int, str | None, int] | None:
        tasks, callback = self._tasks(), self._read_u32(self._symbols.main_callback2)
        menu, summary = self._read_u32(self._symbols.party_menu_internal), self._read_u32(self._symbols.summary_screen)
        screen, cursor = None, 0
        if sym.PARTY_LEARN_ASK in tasks or sym.PARTY_LEARN_STOP in tasks:
            screen, cursor = "ask" if sym.PARTY_LEARN_ASK in tasks else "stop", self._read_u8(self._symbols.yes_no_cursor)
        elif sym.PARTY_LEARN_TEXTS & tasks.keys():
            screen = "text" if self._printer_waits(sym.PARTY_MENU_PRINTER) else None
        elif not (
            sym.PARTY_LEARN_RETURN in tasks
            or callback in (sym.CB2_PARTY_LEARN_TO_LIST, sym.CB2_PARTY_LEARN_FROM_LIST)
            or (sym.TASK_PARTY_MENU_CLOSE in tasks and self._read_u32(menu + sym.PARTY_MENU_EXIT) == sym.CB2_PARTY_LEARN_TO_LIST)
            or (callback == sym.CB2_PARTY_MENU_OPEN and self._read_u32(menu + sym.PARTY_MENU_TASK) == sym.PARTY_LEARN_RETURN)
            or (summary and self._read_u32(summary + sym.SUMMARY_RETURN) == sym.CB2_PARTY_LEARN_FROM_LIST)
        ):
            return None
        return self._read_u8(self._symbols.party_menu_slot), self._read_u16(self._symbols.party_menu_move), screen, cursor

    def _move_list_ready(self) -> bool:
        """The list of moves to forget takes input: it is the screen, its task runs, and it has faded in."""
        fading = self._read_u8(self._symbols.palette_fade + sym.PALETTE_FADE_FLAGS) & sym.PALETTE_FADE_ACTIVE
        return self._read_u32(self._symbols.main_callback2) == sym.CB2_MOVE_LIST and self._task_running(sym.TASK_MOVE_LIST) and not fading

    def _battle_menu(self) -> tuple[str, int] | None:
        """The battle menu taking input now and its cursor: "action" (fight, bag, party, run), "move", or a screen of a switch."""
        handler = self._read_u32(self._symbols.controller_func)
        if handler in sym.CHOOSE_ACTION:
            return "action", self._read_u8(self._symbols.action_cursor)
        if handler in sym.CHOOSE_MOVE:
            return "move", self._read_u8(self._symbols.move_cursor)
        return self._switch_screen()

    def _switch_screen(self) -> tuple[str, int] | None:
        """The screen of a switch that takes input now and its cursor: "switch prompt" (yes/no), "party", or "party member"."""
        if self._read_u32(self._symbols.main_callback2) == sym.CB2_PARTY_SCREEN:
            fading = self._read_u8(self._symbols.palette_fade + sym.PALETTE_FADE_FLAGS) & sym.PALETTE_FADE_ACTIVE
            if fading or self._read_u8(self._symbols.party_menu_action) == sym.PARTY_USE_ITEM:
                return None
            if self._task_running(sym.TASK_CHOOSE_MEMBER):
                # CANCEL is the row under the last member
                return "party", min(self._read_u8(self._symbols.party_menu_slot), self._read_u8(self._symbols.player_party_count))
            return ("party member", self._read_u8(self._symbols.yes_no_cursor)) if self._task_running(sym.TASK_MEMBER_MENU) else None
        box = self._symbols.battle_yes_no_cursor
        if self._read_u32(self._symbols.battle_script) in (sym.USE_NEXT_ASK, sym.WILL_CHANGE_ASK) and self._read_u8(box - 1) == sym.YES_NO_BOX_OPEN:
            return "switch prompt", self._read_u8(box)
        return None

    def _battle_input_ready(self) -> bool:
        """Whether a press changes the game now: a menu or prompt is open, or the message printer waits for a button.

        False while the game draws, animates, or prints a message (or pauses between texts); a press
        then is dropped.
        """
        if self._battle_menu() or (self._learn_move() or {}).get("options"):
            return True
        # Oak's text box covers the message window, so while its printer runs, it alone decides
        return self._printer_waits(sym.OAK_PRINTER if self._printer(sym.OAK_PRINTER)[0] else sym.BATTLE_PRINTER)

    def _printer(self, window: int) -> tuple[bool, int]:
        """Whether a window's message printer is active, and its state."""
        active, state = self._emulator.read(self._symbols.text_printer + window * sym.PRINTER_SIZE + sym.PRINTER_ACTIVE, 2)
        return active == 1, state

    def _printer_waits(self, window: int) -> bool:
        """Whether a window's message printer waits for a button."""
        active, state = self._printer(window)
        return active and state in sym.PRINTER_WAIT_STATES

    def _battle_options(self, moves: list[dict[str, Any]], trainer: bool, foe: dict[str, Any]) -> list[dict[str, Any]]:
        """Each option carries the exact keys that choose it from the menu on screen.

        Empty while the battle shows messages or animations; then confirming is
        the only thing to do.
        """
        handler = self._read_u32(self._symbols.controller_func)
        if handler in sym.CHOOSE_ACTION:
            cursor = self._read_u8(self._symbols.action_cursor)
            to_fight = _grid_keys(cursor, sym.ACTION_FIGHT) + ["A"]
            # the move menu reopens where its cursor was left, so plan from that slot
            options = [{**move, "keys": to_fight + _grid_keys(self._read_u8(self._symbols.move_cursor), slot) + ["A"]} for slot, move in enumerate(moves)]
            if moves and not any(move["uses_left"] for move in moves):
                # with nothing left to choose, FIGHT itself makes the game attack with Struggle
                options.append({"id": "struggle", "kind": "fallback", "power": sym.STRUGGLE_POWER, "keys": to_fight})
            if not self._held_in_battle():
                options += [{**member, "keys": _grid_keys(cursor, sym.ACTION_PARTY) + ["A"]} for _, member in self._switch_members(foe)]
            options.append({"id": "bag", "kind": "item", "keys": _grid_keys(cursor, sym.ACTION_BAG) + ["A"]})
            if not trainer:
                options.append({"id": "run", "kind": "flee", "keys": _grid_keys(cursor, sym.ACTION_RUN) + ["A"]})
            return options
        if handler in sym.CHOOSE_MOVE:
            cursor = self._read_u8(self._symbols.move_cursor)
            return [{**move, "keys": _grid_keys(cursor, slot) + ["A"]} for slot, move in enumerate(moves)]
        return self._switch_options(foe)

    # Switching to another party member. It takes several screens; a member keeps its id on all of them, and its `keys`
    # lead from the screen open now towards it.

    def _switch_options(self, foe: dict[str, Any]) -> list[dict[str, Any]]:
        """The choices on the screen of a switch that takes input: the members that can take over, and "stay" or "run" where the game allows it."""
        found = self._switch_screen()
        if found is None:
            return []
        screen, cursor = found
        members = self._switch_members(foe)
        if screen == "switch prompt":  # YES opens the party screen
            yes, no = _column_keys(cursor, 0) + ["A"], _column_keys(cursor, 1) + ["A"]
            switches = [{**member, "keys": yes} for _, member in members]
            if self._read_u32(self._symbols.battle_script) == sym.USE_NEXT_ASK:
                return [*switches, {"id": "run", "kind": "flee", "keys": no}]
            return [{"id": "stay", "kind": "stay", "keys": no}, *switches]
        action = self._read_u8(self._symbols.party_menu_action)
        options = [] if action == sym.PARTY_MUST_CHOOSE else [{"id": "stay", "kind": "stay", "keys": ["B"]}]
        if action in (sym.PARTY_CHOOSE, sym.PARTY_MUST_CHOOSE):
            chosen = self._read_u8(self._symbols.party_menu_slot)
            for position, member in members:
                if screen == "party":
                    keys = _column_keys(cursor, position) + ["A"]
                else:
                    keys = _column_keys(cursor, 0) + ["A"] if position == chosen else ["B"]
                options.append({**member, "keys": keys})
        return options

    def _switch_members(self, foe: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
        """(position in the party, option without its keys) for each member that can fight and is not in the battle yet.

        None in a double battle: the adapter reads only one of our two battlers there.
        """
        if self._read_u32(self._symbols.battle_type_flags) & sym.BATTLE_TYPE_DOUBLE:
            return []
        on_screen = self._read_u32(self._symbols.main_callback2) == sym.CB2_PARTY_SCREEN
        fighting = 0 if on_screen else self._read_u16(self._symbols.battler_party_indexes)
        party, identity = ram_state.read_party(self._emulator, self._symbols), ram_state.party_identity(self._emulator, self._symbols)
        decoder = BattleDecoder(self._emulator.read, self._symbols)
        members = []
        for position, (mon, (personality, egg)) in enumerate(zip(party, identity)):
            if position == fighting or mon.hp == 0 or egg:
                continue
            name = species_name(mon.species)
            twins = sorted(other for (other, _), peer in zip(identity, party) if peer.species == mon.species)
            number = twins.index(personality)  # the same on every screen, though the party screen shows another order
            moves = []
            for move_id, uses_left in ram_state.party_moves(self._emulator, self._symbols, position):
                move = decoder.move(move_id)
                moves.append({"id": move["id"], "power": move["power"], "uses_left": uses_left})
                if foe["hp"]:  # a fainted opponent is not the one it would face
                    moves[-1]["effectiveness"] = effectiveness(move["type"], foe["types"])
            members.append(
                (position, {"id": f"switch to {name.lower()}" + (f" {number + 1}" if number else ""), "kind": "switch", "name": name, "level": mon.level, "hp": mon.hp, "max_hp": mon.max_hp, "moves": moves})
            )
        return members

    def _held_in_battle(self) -> bool:
        """The game refuses a switch now: our battler is wrapped or held by a move, or the opponent's ability keeps it in."""
        ours, foe = self._symbols.battle_mons, self._symbols.battle_mons + sym.BATTLER_SIZE
        types = {self._read_u8(ours + sym.BM_TYPE1), self._read_u8(ours + sym.BM_TYPE2)}
        ability = self._read_u8(foe + sym.BM_ABILITY)
        return bool(
            self._read_u32(ours + sym.BM_STATUS2) & sym.STATUS2_HOLDS
            or ability == sym.ABILITY_SHADOW_TAG
            or (ability == sym.ABILITY_ARENA_TRAP and sym.TYPE_FLYING not in types and self._read_u8(ours + sym.BM_ABILITY) != sym.ABILITY_LEVITATE)
            or (ability == sym.ABILITY_MAGNET_PULL and sym.TYPE_STEEL in types)
        )

    def _context(self) -> str:
        if self._read_u8(self._symbols.main_flags) & sym.IN_BATTLE_BIT:
            # the battle has begun but its Pokémon are not loaded: the last battle's would show
            return "busy" if self._read_u32(self._symbols.battle_main_func) in sym.BATTLE_DATA_LOADING else "battle"
        if self._easy_chat_open():
            return "menu"
        if self._read_u32(self._symbols.main_callback1) != sym.CB1_OVERWORLD:
            return "busy"  # a warp is loading the new map: its id is read, its player and objects are not
        if self._text_box_drawn():
            return "menu" if self._task_running(sym.TASK_YES_NO) or self._shop_menu_open() else "dialogue"
        if self._read_u8(self._symbols.input_locked) == sym.INPUT_LOCKED:
            return "busy"
        return "overworld"

    def _tasks(self) -> dict[int, tuple[int, ...]]:
        """The game's running tasks: each one's function and its sixteen words of data."""
        raw = self._emulator.read(self._symbols.tasks, sym.TASK_COUNT * sym.TASK_SIZE)
        return {
            struct.unpack_from("<I", raw, at)[0]: struct.unpack_from("<16H", raw, at + sym.TASK_DATA)
            for at in range(0, len(raw), sym.TASK_SIZE)
            if raw[at + sym.TASK_ACTIVE]
        }

    def _task_running(self, function: int) -> bool:
        return function in self._tasks()

    def _shop_menu_open(self) -> bool:
        """The mart clerk's menu takes input: its task runs and sMenu holds its three slots."""
        return self._task_running(sym.TASK_SHOP_MENU) and self._read_u8(self._symbols.yes_no_cursor + sym.MENU_LAST_SLOT) == len(sym.SHOP_OPTIONS) - 1

    def _easy_chat_open(self) -> bool:
        """The word editor takes input: its screen callback is set and its run task (not the init task) is live."""
        return self._read_u32(self._symbols.main_callback2) == sym.CB2_EASY_CHAT and self._task_running(sym.TASK_EASY_CHAT)

    def _easy_chat_prompt_state(self) -> int:
        """The editor's own state byte; read through its screen struct, so it cannot outlive the editor."""
        screen = self._read_u32(self._symbols.easy_chat_screen)
        if not 0x02000000 <= screen < 0x02040000 - sym.EASY_CHAT_PROMPT_STATE:
            return 0
        return self._read_u8(screen + sym.EASY_CHAT_PROMPT_STATE)

    def _easy_chat_menu(self) -> dict[str, Any]:
        """The editor itself leaves through B, which asks "Quit editing?"; UP moves the cursor from NO to YES, A confirms.

        With a prompt up, the editor is a yes/no whose YES is the way out. Without it, the one option is to quit,
        and `exit_keys` are the presses that do it from here. Whether a prompt is up comes from the editor's state, never
        from the yes/no cursor bytes, which keep the last prompt's values after it is gone.
        """
        state = self._easy_chat_prompt_state()
        if state in (sym.EASY_CHAT_QUIT_STATE, sym.EASY_CHAT_CONFIRM_STATE):
            name, prompt = ("easy_chat_quit", "Quit the word editor?") if state == sym.EASY_CHAT_QUIT_STATE else ("easy_chat_confirm", "Keep the phrase as shown?")
            return {"name": name, "prompt": prompt, "options": ["YES", "NO"], "cursor": self._read_u8(self._symbols.yes_no_cursor), "exit": 0}
        return {"name": "easy_chat", "prompt": "The word editor (a phrase-writing screen)", "options": ["QUIT"], "cursor": 0, "exit": 0, "exit_keys": ["B", "UP", "A"]}

    def _menu(self) -> dict[str, Any]:
        """The menu under the question the text box shows; `exit` is the option that leaves without choosing anything."""
        if self._easy_chat_open():
            return self._easy_chat_menu()
        cursor = self._read_u8(self._symbols.yes_no_cursor)
        if self._task_running(sym.TASK_YES_NO):
            return {"name": "yes_no", "prompt": self._dialogue()["text"], "options": ["YES", "NO"], "cursor": cursor, "exit": 1}
        return {"name": "shop", "prompt": self._dialogue()["text"], "options": list(sym.SHOP_OPTIONS), "cursor": cursor, "exit": len(sym.SHOP_OPTIONS) - 1}

    def _screen(self) -> str | None:
        """Which menu is open while the game is busy with one: the Start menu or a full-screen menu."""
        if self._task_running(sym.TASK_START_MENU):
            return "start menu"
        return sym.CB2_SCREENS.get(self._read_u32(self._symbols.main_callback2))

    def _header_objects(self) -> list[dict[str, Any]]:
        """Every object the map header places that the game has not removed (a flag marks a picked-up item or a beaten trainer)."""
        events = self._read_u32(self._symbols.map_header + sym.MAP_EVENTS)
        count = self._read_u8(events + sym.EVENTS_OBJECT_COUNT)
        table = self._read_u32(events + sym.EVENTS_OBJECTS)
        objects = []
        for index in range(count):
            raw = self._emulator.read(table + index * sym.OBJECT_TEMPLATE_SIZE, sym.OBJECT_TEMPLATE_SIZE)
            flag = struct.unpack_from("<H", raw, sym.TPL_FLAG)[0]
            if flag and self._flag(flag):
                continue
            x, y = struct.unpack_from("<hh", raw, sym.TPL_COORDS)
            objects.append({"local_id": raw[sym.TPL_LOCAL_ID], "graphics": raw[sym.TPL_GRAPHICS], "position": [x, y], "facing": None})
        return objects

    def _triggers(self) -> list[tuple[int, int]]:
        """Tiles where stepping starts a script that is armed now (the guard that stops you until the errand is done)."""
        events = self._read_u32(self._symbols.map_header + sym.MAP_EVENTS)
        count = self._read_u8(events + sym.EVENTS_COORD_COUNT)
        table = self._read_u32(events + sym.EVENTS_COORDS)
        tiles = []
        for index in range(count):
            x, y, _, variable, value, _ = struct.unpack_from("<hhHHHH", self._emulator.read(table + index * sym.COORD_EVENT_SIZE, 12))
            if variable >= sym.FIRST_VAR and self._var(variable) == value and (x, y) not in tiles:
                tiles.append((x, y))
        return tiles

    def _flag(self, flag: int) -> bool:
        return bool(self._read_u8(self._save_block1() + sym.SB1_FLAGS + flag // 8) >> (flag % 8) & 1)

    def _var(self, variable: int) -> int:
        return self._read_u16(self._save_block1() + sym.SB1_VARS + (variable - sym.FIRST_VAR) * 2)

    def _text_box_drawn(self) -> bool:
        """Whether a text box is on screen. The game's own script flags stay set through cutscenes with no box."""
        corner = self._read_u16(self._symbols.text_box_tiles)
        layer = self._read_u16(sym.BG0_CONTROL)
        return corner == sym.TEXT_BOX_TOP_LEFT and layer & sym.BG_SCREEN_BASE_MASK == sym.FIELD_BG_SCREEN_BASE

    def _dialogue(self) -> dict[str, Any]:
        """The text the box shows now (not the whole message) and whether more of it follows on later screens."""
        raw = self._emulator.read(self._symbols.string_var4, sym.MESSAGE_MAX)
        printer_at = self._read_u32(self._symbols.text_printer) - self._symbols.string_var4
        text, more = on_screen(raw, printer_at if 0 <= printer_at <= sym.MESSAGE_MAX else 0)
        return {"text": text, "more": more}

    def _object_events(self) -> list[dict[str, Any]]:
        objects = []
        for index in range(sym.OBJECT_EVENT_COUNT):
            base = self._symbols.object_events + index * sym.OBJECT_EVENT_SIZE
            if not self._read_u32(base) & 1:
                continue
            x, y = struct.unpack("<hh", self._emulator.read(base + sym.OBJ_COORDS, 4))
            objects.append(
                {
                    "local_id": self._read_u8(base + sym.OBJ_LOCAL_ID),
                    "graphics": self._read_u8(base + sym.OBJ_GRAPHICS),
                    "position": [x - sym.MAP_OFFSET, y - sym.MAP_OFFSET],
                    "facing": sym.FACING.get(self._read_u8(base + sym.OBJ_FACING) & 0xF),
                }
            )
        return objects

    def _warps(self) -> list[tuple[int, int, int, int]]:
        events = self._read_u32(self._symbols.map_header + sym.MAP_EVENTS)
        count = self._read_u8(events + sym.EVENTS_WARP_COUNT)
        table = self._read_u32(events + sym.EVENTS_WARPS)
        warps = []
        for index in range(count):
            x, y, _, _, num, group = struct.unpack("<hhBBBB", self._emulator.read(table + index * sym.WARP_SIZE, sym.WARP_SIZE))
            warps.append((x, y, group, num))
        return warps

    def _metatile_behavior(self, x: int, y: int) -> int | None:
        """The behaviour of the metatile at map tile (x, y), or None off the map."""
        width, height, pointer = struct.unpack("<iiI", self._emulator.read(self._symbols.backup_map_layout, 12))
        if not (0 <= x < width - sym.MAP_OFFSET - sym.MAP_OFFSET_RIGHT and 0 <= y < height - 2 * sym.MAP_OFFSET):
            return None
        cell = pointer + ((y + sym.MAP_OFFSET) * width + x + sym.MAP_OFFSET) * 2
        metatile = self._read_u16(cell) & sym.METATILE_ID_MASK
        layout = self._read_u32(self._symbols.map_header + sym.MAP_LAYOUT)
        primary = self._read_u32(layout + sym.LAYOUT_PRIMARY_TILESET)
        secondary = self._read_u32(layout + sym.LAYOUT_PRIMARY_TILESET + 4)
        tileset, index = (primary, metatile) if metatile < sym.PRIMARY_METATILES else (secondary, metatile - sym.PRIMARY_METATILES)
        return self._read_u32(self._read_u32(tileset + sym.TILESET_ATTRIBUTES) + index * 4) & sym.BEHAVIOR_MASK

    def _connections(self) -> list[tuple[str, tuple[int, int]]]:
        """Map edges that lead straight into a neighboring map (no warp)."""
        pointer = self._read_u32(self._symbols.map_header + sym.MAP_CONNECTIONS)
        if not pointer:
            return []
        count, table = struct.unpack("<iI", self._emulator.read(pointer, 8))
        out = []
        for index in range(max(0, min(count, 8))):
            raw = self._emulator.read(table + index * sym.CONNECTION_SIZE, sym.CONNECTION_SIZE)
            side = sym.CONNECTION_SIDES.get(raw[0])
            if side:
                out.append((side, (raw[8], raw[9])))
        return out

    def _grid(self) -> list[str]:
        """Collision for the current map, without the layout's border."""
        width, height, pointer = struct.unpack("<iiI", self._emulator.read(self._symbols.backup_map_layout, 12))
        cells = self._emulator.read(pointer, width * height * 2)
        rows = []
        for y in range(sym.MAP_OFFSET, height - sym.MAP_OFFSET):
            row = []
            for x in range(sym.MAP_OFFSET, width - sym.MAP_OFFSET_RIGHT):
                value = struct.unpack_from("<H", cells, (y * width + x) * 2)[0]
                row.append("#" if value >> sym.COLLISION_SHIFT & sym.COLLISION_MASK else ".")
            rows.append("".join(row))
        return rows

    def _map_kind(self, group: int, num: int) -> str:
        """Whether a map is outdoors or indoors, from its header's map type in the ROM."""
        header = self._read_u32(self._read_u32(self._symbols.map_groups + 4 * group) + 4 * num)
        kind = self._read_u8(header + sym.MAP_TYPE)
        if kind in sym.OUTDOOR_MAP_TYPES:
            return "outdoors"
        return "indoors" if kind in sym.INDOOR_MAP_TYPES else "other"

    def _read_u8(self, address: int) -> int:
        return self._emulator.read(address, 1)[0]

    def _read_u16(self, address: int) -> int:
        return struct.unpack("<H", self._emulator.read(address, 2))[0]

    def _read_s16(self, address: int) -> int:
        return struct.unpack("<h", self._emulator.read(address, 2))[0]

    def _read_u32(self, address: int) -> int:
        return struct.unpack("<I", self._emulator.read(address, 4))[0]

    def _save_block1(self) -> int:
        return self._read_u32(self._symbols.save_block1_ptr)

    def _location(self) -> dict[str, int]:
        base = self._save_block1()
        return {
            "map_group": struct.unpack("b", self._emulator.read(base + sym.SB1_MAP_GROUP, 1))[0],
            "map_num": struct.unpack("b", self._emulator.read(base + sym.SB1_MAP_NUM, 1))[0],
            "x": self._read_s16(base + sym.SB1_POS_X),
            "y": self._read_s16(base + sym.SB1_POS_Y),
        }

    def _badges(self) -> list[bool]:
        flags = self._save_block1() + sym.SB1_FLAGS
        result = []
        for index in range(sym.NUM_BADGES):
            flag = sym.FLAG_BADGE01_GET + index
            result.append(bool(self._read_u8(flags + flag // 8) >> (flag % 8) & 1))
        return result

    def _party(self) -> list[dict[str, int]]:
        count = min(self._read_u8(self._symbols.player_party_count), sym.PARTY_SIZE)
        party = []
        for slot in range(count):
            base = self._symbols.player_party + slot * sym.MON_SIZE
            party.append(
                {
                    "level": self._read_u8(base + sym.MON_LEVEL),
                    "hp": self._read_u16(base + sym.MON_HP),
                    "max_hp": self._read_u16(base + sym.MON_MAX_HP),
                }
            )
        return party


def _object_role(graphics: int) -> str:
    """item, obstacle (object) or person: told apart by the sprite the game gives the object."""
    if graphics == sym.ITEM_BALL_GRAPHICS:
        return "item"
    return "object" if graphics in sym.OBSTACLE_GRAPHICS else "person"


def _edge_tile(grid: list[str], side: str) -> tuple[int, int] | None:
    """The walkable tile on one edge of the map closest to that edge's middle."""
    if not grid:
        return None
    height, width = len(grid), len(grid[0])
    if side in ("north", "south"):
        y = 0 if side == "north" else height - 1
        tiles = [(x, y) for x in range(width) if grid[y][x] == "."]
        middle = width / 2
        return min(tiles, key=lambda t: abs(t[0] - middle), default=None)
    x = 0 if side == "west" else width - 1
    tiles = [(x, y) for y in range(height) if grid[y][x] == "."]
    middle = height / 2
    return min(tiles, key=lambda t: abs(t[1] - middle), default=None)


def _grid_keys(cursor: int, target: int) -> list[str]:
    """Keys that move a 2x2 menu cursor (0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right)."""
    keys = []
    if cursor % 2 != target % 2:
        keys.append("RIGHT" if target % 2 else "LEFT")
    if cursor // 2 != target // 2:
        keys.append("DOWN" if target // 2 else "UP")
    return keys


def _column_keys(cursor: int, target: int) -> list[str]:
    """Keys that move a one-column menu cursor."""
    return ["DOWN" if target > cursor else "UP"] * abs(target - cursor)


def _meta_path(state_path: Path) -> Path:
    return state_path.with_name(state_path.name + ".json")
