"""A deterministic extractor of FireRed's RAM state, as plain data.

`extract` reads the emulator once per call and returns the same `RamState`
for the same bytes: no frames are run, nothing is random, and a save-state
round trip yields an equal state. It reads map bank/ID and player x/y from
SaveBlock1, the badge bitmask and event flags from its flag array, the party
(species, HP, moves — the encrypted block is decrypted in place, purely), and
the key-items pocket. Agents never see this; graders and the save-state
comparison CLI consume `to_dict()`.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any

from environments.pokemon_firered import symbols as sym
from environments.pokemon_firered.emulator import Emulator


@dataclass(frozen=True)
class PartyMon:
    species: int
    level: int
    hp: int
    max_hp: int
    moves: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"species": self.species, "level": self.level, "hp": self.hp, "max_hp": self.max_hp, "moves": list(self.moves)}


@dataclass(frozen=True)
class RamState:
    map_group: int
    map_num: int
    x: int
    y: int
    badges: int  # bitmask: bit i is badge i (Brock = bit 0, ...), same order as FireRedEnv's badge list
    party: tuple[PartyMon, ...]
    key_items: tuple[int, ...]  # item ids in the key-items pocket, empty slots dropped
    events: dict[str, bool]  # named event flags, so graders never see a raw flag id

    def to_dict(self) -> dict[str, Any]:
        return {
            "map": [self.map_group, self.map_num],
            "x": self.x,
            "y": self.y,
            "badges": self.badges,
            "badge_count": bin(self.badges).count("1"),
            "party": [mon.to_dict() for mon in self.party],
            "key_items": list(self.key_items),
            "events": dict(self.events),
        }


def read_flag(emulator: Emulator, symbols: sym.Symbols, flag_id: int) -> bool:
    base = _read_u32(emulator, symbols.save_block1_ptr) + sym.SB1_FLAGS
    return bool(emulator.read(base + flag_id // 8, 1)[0] >> (flag_id % 8) & 1)


def extract(emulator: Emulator, symbols: sym.Symbols) -> RamState:
    save_block1 = _read_u32(emulator, symbols.save_block1_ptr)
    map_group = struct.unpack("b", emulator.read(save_block1 + sym.SB1_MAP_GROUP, 1))[0]
    map_num = struct.unpack("b", emulator.read(save_block1 + sym.SB1_MAP_NUM, 1))[0]
    x, y = struct.unpack("<hh", emulator.read(save_block1 + sym.SB1_POS_X, 4))
    badges = 0
    for index in range(sym.NUM_BADGES):
        if read_flag(emulator, symbols, sym.FLAG_BADGE01_GET + index):
            badges |= 1 << index
    return RamState(
        map_group=map_group,
        map_num=map_num,
        x=x,
        y=y,
        badges=badges,
        party=read_party(emulator, symbols),
        key_items=_key_items(emulator, symbols, save_block1),
        events={
            "got_starter": read_flag(emulator, symbols, sym.FLAG_SYS_POKEMON_GET),
            "got_pokedex": read_flag(emulator, symbols, sym.FLAG_SYS_POKEDEX_GET),
        },
    )


def decrypt_pokemon_block(raw: bytes) -> bytes:
    """The 48 encrypted bytes of a struct Pokemon, decrypted: each u32 word XOR personality ^ otId."""
    personality, ot_id = struct.unpack_from("<II", raw, sym.MON_PERSONALITY)
    key = personality ^ ot_id
    return b"".join(struct.pack("<I", word ^ key) for word in struct.unpack_from("<12I", raw, sym.MON_ENCRYPTED))


def read_party(emulator: Emulator, symbols: sym.Symbols) -> tuple[PartyMon, ...]:
    count = min(emulator.read(symbols.player_party_count, 1)[0], sym.PARTY_SIZE)
    party = []
    for slot in range(count):
        raw = emulator.read(symbols.player_party + slot * sym.MON_SIZE, sym.MON_SIZE)
        block = decrypt_pokemon_block(raw)  # 48 decrypted bytes, offsets relative to MON_ENCRYPTED
        order = sym.SUBSTRUCT_ORDERS[struct.unpack_from("<I", raw, sym.MON_PERSONALITY)[0] % 24]
        growth = 12 * order.index(sym.SUBSTRUCT_GROWTH)
        attacks = 12 * order.index(sym.SUBSTRUCT_ATTACKS)
        species = struct.unpack_from("<H", block, growth + sym.GROWTH_SPECIES)[0]
        moves = tuple(move for move in struct.unpack_from("<4H", block, attacks + sym.ATTACKS_MOVES) if move)
        party.append(
            PartyMon(
                species=species,
                level=raw[sym.MON_LEVEL],
                hp=struct.unpack_from("<H", raw, sym.MON_HP)[0],
                max_hp=struct.unpack_from("<H", raw, sym.MON_MAX_HP)[0],
                moves=moves,
            )
        )
    return tuple(party)


def party_identity(emulator: Emulator, symbols: sym.Symbols) -> list[tuple[int, bool]]:
    """(personality, is an egg) for each party member. The personality tells two of one species apart wherever they stand."""
    count = min(emulator.read(symbols.player_party_count, 1)[0], sym.PARTY_SIZE)
    raws = [emulator.read(symbols.player_party + slot * sym.MON_SIZE, sym.MON_SIZE) for slot in range(count)]
    return [(struct.unpack_from("<I", raw, sym.MON_PERSONALITY)[0], bool(raw[sym.MON_FLAGS] & sym.MON_IS_EGG)) for raw in raws]


def party_moves(emulator: Emulator, symbols: sym.Symbols, slot: int) -> list[tuple[int, int]]:
    """(move id, uses left) for each move of the party member in `slot`, in menu order."""
    raw = emulator.read(symbols.player_party + slot * sym.MON_SIZE, sym.MON_SIZE)
    block = decrypt_pokemon_block(raw)
    attacks = 12 * sym.SUBSTRUCT_ORDERS[struct.unpack_from("<I", raw, sym.MON_PERSONALITY)[0] % 24].index(sym.SUBSTRUCT_ATTACKS)
    moves = struct.unpack_from("<4H", block, attacks + sym.ATTACKS_MOVES)
    return [(move, block[attacks + sym.ATTACKS_PP + index]) for index, move in enumerate(moves) if move]


def _key_items(emulator: Emulator, symbols: sym.Symbols, save_block1: int) -> tuple[int, ...]:
    raw = emulator.read(save_block1 + sym.SB1_KEY_ITEMS, sym.KEY_ITEM_SLOTS * sym.ITEM_SLOT_SIZE)
    return tuple(
        struct.unpack_from("<H", raw, slot * sym.ITEM_SLOT_SIZE)[0]
        for slot in range(sym.KEY_ITEM_SLOTS)
        if struct.unpack_from("<H", raw, slot * sym.ITEM_SLOT_SIZE)[0]
    )


def _read_u32(emulator: Emulator, address: int) -> int:
    return struct.unpack("<I", emulator.read(address, 4))[0]
