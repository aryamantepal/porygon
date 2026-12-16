"""A tiny stand-in for mGBA that lays out FireRed memory the way the adapter reads it."""

from __future__ import annotations

import struct
from pathlib import Path

from environments.protocol import Frame
from environments.pokemon_firered import symbols as sym
from environments.pokemon_firered.buttons import Button

SYMBOLS = sym.TABLES[("BPRE", 0)]
SAVE_BLOCK1 = 0x02025000
SAVE_BLOCK2 = 0x0202A000
BAG_KEY = 0xD0E57D70  # the encryption key in SaveBlock2: a bag slot holds its count XORed with the low half
MAP_EVENTS = 0x02030000  # struct MapEvents, then one warp
MAP_CELLS = 0x02030100  # collision cells for a 5x3 map plus the 7-tile border
MAP_W, MAP_H = 5, 3
MAP_LAYOUT, TILESET, ATTRIBUTES = 0x02030400, 0x02030440, 0x02030480  # the layout's tilesets: every metatile is a door
EWRAM, IWRAM = 0x02000000, 0x03000000
WIDTH, HEIGHT = 240, 160


class FakeGBA:
    def __init__(self, rom_path: Path, game_code: str = "BPRE", revision: int = 0) -> None:
        self._header = bytearray(0xC0)
        self._header[0xAC:0xB0] = game_code.encode("ascii")
        self._header[0xBC] = revision
        self._rom = bytearray(0x1000000)  # past the header: ROM tables tests fill in (moves, names)
        self._ewram = bytearray(0x40000)
        self._iwram = bytearray(0x8000)
        self._io = bytearray(0x400)  # I/O registers, all zero
        self._frames = 0
        self._keys = 0
        self._held_last_frame = 0
        self._write(SYMBOLS.save_block1_ptr, struct.pack("<I", SAVE_BLOCK1))
        self._write(SYMBOLS.save_block2_ptr, struct.pack("<I", SAVE_BLOCK2))
        self._write(SAVE_BLOCK2 + sym.SB2_ENCRYPTION_KEY, struct.pack("<I", BAG_KEY))
        self._write(SAVE_BLOCK1 + sym.SB1_MAP_GROUP, bytes([3, 0]))
        self._write(SAVE_BLOCK1 + sym.SB1_POS_X, struct.pack("<hh", 5, 7))
        self._write(SYMBOLS.main_callback1, struct.pack("<I", sym.CB1_OVERWORLD))  # the map is stable
        self._write(SYMBOLS.player_party_count, bytes([1]))
        party = SYMBOLS.player_party
        self._write(party + sym.MON_LEVEL, bytes([5]))
        self._write(party + sym.MON_HP, struct.pack("<HH", 19, 20))
        # one warp at (1, 0) to map 3.1
        self._write(SYMBOLS.map_header + sym.MAP_EVENTS, struct.pack("<I", MAP_EVENTS))
        self._write(MAP_EVENTS, bytes([0, 1, 0, 0]) + struct.pack("<II", 0, MAP_EVENTS + 0x20))
        self._write(MAP_EVENTS + 0x20, struct.pack("<hhBBBB", 1, 0, 0, 0, 1, 3))
        self._write(SYMBOLS.map_header + sym.MAP_LAYOUT, struct.pack("<I", MAP_LAYOUT))
        self._write(MAP_LAYOUT + sym.LAYOUT_PRIMARY_TILESET, struct.pack("<II", TILESET, TILESET))
        self._write(TILESET + sym.TILESET_ATTRIBUTES, struct.pack("<I", ATTRIBUTES))
        self._write(ATTRIBUTES, struct.pack("<I", 0x60))  # metatile 0, which every cell holds, is a non-animated door
        # collision: the top-left tile of the map is a wall
        width, height = MAP_W + sym.MAP_OFFSET + sym.MAP_OFFSET_RIGHT, MAP_H + 2 * sym.MAP_OFFSET
        self._write(SYMBOLS.backup_map_layout, struct.pack("<iiI", width, height, MAP_CELLS))
        wall = (sym.MAP_OFFSET * width + sym.MAP_OFFSET) * 2
        self._write(MAP_CELLS + wall, struct.pack("<H", 1 << sym.COLLISION_SHIFT))
        # the player object, mirroring SaveBlock1's position
        self._write(SYMBOLS.object_events, struct.pack("<I", 1))
        self._write(SYMBOLS.object_events + sym.OBJ_LOCAL_ID, bytes([sym.PLAYER_LOCAL_ID]))
        self._sync_player_object()

    def set_badge(self, index: int) -> None:
        self.set_flag(sym.FLAG_BADGE01_GET + index)

    def set_flag(self, flag_id: int) -> None:
        address = SAVE_BLOCK1 + sym.SB1_FLAGS + flag_id // 8
        self._write(address, bytes([self.read(address, 1)[0] | 1 << flag_id % 8]))

    def set_map(self, group: int, num: int) -> None:
        self._write(SAVE_BLOCK1 + sym.SB1_MAP_GROUP, bytes([group & 0xFF, num & 0xFF]))

    def set_position(self, x: int, y: int) -> None:
        self._write(SAVE_BLOCK1 + sym.SB1_POS_X, struct.pack("<hh", x, y))
        self._sync_player_object()

    def give_mon(self, slot: int, species: int, moves: tuple[int, ...] = (), level: int = 5, hp: int = 19, max_hp: int = 20, personality: int = 0, ot_id: int = 0, pp: tuple[int, ...] = ()) -> None:
        """Write a party member the way the game stores it: species and moves inside the encrypted block."""
        raw = bytearray(sym.MON_SIZE)
        struct.pack_into("<II", raw, sym.MON_PERSONALITY, personality, ot_id)
        order = sym.SUBSTRUCT_ORDERS[personality % 24]
        block = bytearray(sym.MON_ENCRYPTED_SIZE)
        growth = 12 * order.index(sym.SUBSTRUCT_GROWTH)
        attacks = 12 * order.index(sym.SUBSTRUCT_ATTACKS)
        struct.pack_into("<H", block, growth + sym.GROWTH_SPECIES, species)
        for index, move in enumerate(moves[:4]):
            struct.pack_into("<H", block, attacks + sym.ATTACKS_MOVES + 2 * index, move)
        block[attacks + sym.ATTACKS_PP : attacks + sym.ATTACKS_PP + len(pp)] = bytes(pp)
        key = personality ^ ot_id
        for word in range(12):
            struct.pack_into("<I", raw, sym.MON_ENCRYPTED + 4 * word, struct.unpack_from("<I", block, 4 * word)[0] ^ key)
        raw[sym.MON_LEVEL] = level
        struct.pack_into("<HH", raw, sym.MON_HP, hp, max_hp)
        self._write(SYMBOLS.player_party + slot * sym.MON_SIZE, bytes(raw))
        self._write(SYMBOLS.player_party_count, bytes([max(slot + 1, self.read(SYMBOLS.player_party_count, 1)[0])]))

    def set_key_items(self, item_ids: list[int]) -> None:
        raw = bytearray(sym.KEY_ITEM_SLOTS * sym.ITEM_SLOT_SIZE)
        for slot, item_id in enumerate(item_ids[: sym.KEY_ITEM_SLOTS]):
            struct.pack_into("<HH", raw, slot * sym.ITEM_SLOT_SIZE, item_id, 1 ^ BAG_KEY & 0xFFFF)
        self._write(SAVE_BLOCK1 + sym.SB1_KEY_ITEMS, bytes(raw))

    def set_dex(self, seen: int, owned: int) -> None:
        """Mark the first `seen` and the first `owned` species in the Pokédex."""
        for offset, count in ((sym.SB2_DEX_SEEN, seen), (sym.SB2_DEX_OWNED, owned)):
            self._write(SAVE_BLOCK2 + offset, ((1 << count) - 1).to_bytes(sym.DEX_FLAG_BYTES, "little"))

    def _sync_player_object(self) -> None:
        x, y = struct.unpack("<hh", self.read(SAVE_BLOCK1 + sym.SB1_POS_X, 4))
        base = SYMBOLS.object_events
        self._write(base + sym.OBJ_COORDS, struct.pack("<hh", x + sym.MAP_OFFSET, y + sym.MAP_OFFSET))
        self._write(base + sym.OBJ_FACING, bytes([2]))

    # Emulator

    @property
    def frame_count(self) -> int:
        return self._frames

    def run_frame(self) -> None:
        pressed = self._keys & ~self._held_last_frame
        if pressed & Button.RIGHT.mask:
            x = struct.unpack("<h", self.read(SAVE_BLOCK1 + sym.SB1_POS_X, 2))[0]
            self._write(SAVE_BLOCK1 + sym.SB1_POS_X, struct.pack("<h", x + 1))
            self._sync_player_object()
        self._held_last_frame = self._keys
        self._frames += 1

    def set_keys(self, mask: int) -> None:
        self._keys = mask

    def read(self, address: int, size: int) -> bytes:
        region, offset = self._region(address)
        return bytes(region[offset : offset + size])

    def screen(self) -> Frame:
        x = self.read(SAVE_BLOCK1 + sym.SB1_POS_X, 1)[0]
        return Frame(WIDTH, HEIGHT, bytes([x, 0, 0, 255]) * (WIDTH * HEIGHT))

    def save_state(self) -> bytes:
        return struct.pack("<QII", self._frames, self._keys, self._held_last_frame) + self._ewram + self._iwram

    def load_state(self, state: bytes) -> None:
        self._frames, self._keys, self._held_last_frame = struct.unpack_from("<QII", state)
        body = state[16:]
        self._ewram[:] = body[: len(self._ewram)]
        self._iwram[:] = body[len(self._ewram) :]

    def poke(self, address: int, data: bytes) -> None:
        """Write anywhere (EWRAM, IWRAM, ROM tables); tests use it to lay out memory."""
        self._write(address, data)

    def _write(self, address: int, data: bytes) -> None:
        region, offset = self._region(address)
        region[offset : offset + len(data)] = data

    def _region(self, address: int) -> tuple[bytearray, int]:
        if 0x04000000 <= address < 0x05000000:
            return self._io, address - 0x04000000
        if address >= 0x08000000:
            offset = address - 0x08000000
            return (self._header, offset) if offset < len(self._header) else (self._rom, offset - len(self._header))
        if address >= IWRAM:
            return self._iwram, address - IWRAM
        return self._ewram, address - EWRAM
