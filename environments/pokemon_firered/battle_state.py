"""Structured battle and inventory state decoded from FireRed RAM.

The adapter is the only code that knows the game, so the tables that turn ids
into words (species, types, items) live here too. Everything is a table or a
pure function over memory reads: `BattleDecoder` takes the emulator's `read`
and the symbol table, so tests can drive it with a fake memory and no ROM.

Type ids and the chart are Generation III (pret include/constants/pokemon.h
and src/data/type_matchups.h): 18 types, multipliers 0, 0.5, 1, 2. The battler's
current types are read from RAM (struct BattlePokemon), not looked up from the
species, so the hints always describe the battler as it is right now.
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from typing import Any

from environments.pokemon_firered import symbols as sym
from environments.pokemon_firered.text import decode

Read = Callable[[int, int], bytes]

# Type ids (pret TYPE_* constants). 9 is the unused "???" type.
TYPE_NAMES = (
    "NORMAL", "FIGHTING", "FLYING", "POISON", "GROUND", "ROCK", "BUG", "GHOST", "STEEL", "???",
    "FIRE", "WATER", "GRASS", "ELECTRIC", "PSYCHIC", "ICE", "DRAGON", "DARK",
)

# Attack type -> {defender type: multiplier} for every non-neutral matchup (Gen III chart).
TYPE_CHART: dict[int, dict[int, float]] = {
    0: {5: 0.5, 8: 0.5, 7: 0},  # NORMAL
    1: {0: 2, 5: 2, 8: 2, 15: 2, 17: 2, 2: 0.5, 3: 0.5, 6: 0.5, 14: 0.5, 7: 0},  # FIGHTING
    2: {1: 2, 6: 2, 12: 2, 5: 0.5, 8: 0.5, 13: 0.5},  # FLYING
    3: {12: 2, 3: 0.5, 4: 0.5, 5: 0.5, 7: 0.5, 8: 0},  # POISON
    4: {3: 2, 5: 2, 8: 2, 10: 2, 13: 2, 6: 0.5, 12: 0.5, 2: 0},  # GROUND
    5: {2: 2, 6: 2, 10: 2, 15: 2, 1: 0.5, 4: 0.5, 8: 0.5},  # ROCK
    6: {12: 2, 14: 2, 17: 2, 1: 0.5, 2: 0.5, 3: 0.5, 7: 0.5, 8: 0.5, 10: 0.5},  # BUG
    7: {7: 2, 14: 2, 17: 0.5, 0: 0},  # GHOST
    8: {5: 2, 15: 2, 8: 0.5, 10: 0.5, 11: 0.5, 13: 0.5},  # STEEL
    10: {6: 2, 8: 2, 12: 2, 15: 2, 5: 0.5, 10: 0.5, 11: 0.5, 16: 0.5},  # FIRE
    11: {4: 2, 5: 2, 10: 2, 11: 0.5, 12: 0.5, 16: 0.5},  # WATER
    12: {4: 2, 5: 2, 11: 2, 2: 0.5, 3: 0.5, 6: 0.5, 8: 0.5, 10: 0.5, 12: 0.5, 16: 0.5},  # GRASS
    13: {2: 2, 11: 2, 12: 0.5, 13: 0.5, 16: 0.5, 4: 0},  # ELECTRIC
    14: {1: 2, 3: 2, 8: 0.5, 14: 0.5, 17: 0},  # PSYCHIC
    15: {2: 2, 4: 2, 12: 2, 16: 2, 8: 0.5, 10: 0.5, 11: 0.5, 15: 0.5},  # ICE
    16: {16: 2, 8: 0.5},  # DRAGON
    17: {7: 2, 14: 2, 1: 0.5, 17: 0.5, 8: 0.5},  # DARK
}

# The Kanto dex (FireRed's species), national order, id 1-151; index 0 is no species.
SPECIES_NAMES = ("? " + """
BULBASAUR IVYSAUR VENUSAUR CHARMANDER CHARMELEON CHARIZARD SQUIRTLE WARTORTLE BLASTOISE
CATERPIE METAPOD BUTTERFREE WEEDLE KAKUNA BEEDRILL PIDGEY PIDGEOTTO PIDGEOT RATTATA RATICATE
SPEAROW FEAROW EKANS ARBOK PIKACHU RAICHU SANDSHREW SANDSLASH NIDORAN-F NIDORINA NIDOQUEEN
NIDORAN-M NIDORINO NIDOKING CLEFAIRY CLEFABLE VULPIX NINETALES JIGGLYPUFF WIGGLYTUFF ZUBAT GOLBAT
ODDISH GLOOM VILEPLUME PARAS PARASECT VENONAT VENOMOTH DIGLETT DUGTRIO MEOWTH PERSIAN PSYDUCK
GOLDUCK MANKEY PRIMEAPE GROWLITHE ARCANINE POLIWAG POLIWHIRL POLIWRATH ABRA KADABRA ALAKAZAM
MACHOP MACHOKE MACHAMP BELLSPROUT WEEPINBELL VICTREEBEL TENTACOOL TENTACRUEL GEODUDE GRAVELER
GOLEM PONYTA RAPIDASH SLOWPOKE SLOWBRO MAGNEMITE MAGNETON FARFETCHD DODUO DODRIO SEEL DEWGONG
GRIMER MUK SHELLDER CLOYSTER GASTLY HAUNTER GENGAR ONIX DROWZEE HYPNO KRABBY KINGLER VOLTORB
ELECTRODE EXEGGCUTE EXEGGUTOR CUBONE MAROWAK HITMONLEE HITMONCHAN LICKITUNG KOFFING WEEZING
RHYHORN RHYDON CHANSEY TANGELA KANGASKHAN HORSEA SEADRA GOLDEEN SEAKING STARYU STARMIE
MR-MIME SCYTHER JYNX ELECTABUZZ MAGMAR PINSIR TAUROS MAGIKARP GYARADOS LAPRAS DITTO EEVEE
VAPOREON JOLTEON FLAREON PORYGON OMANYTE OMASTAR KABUTO KABUTOPS AERODACTYL SNORLAX ARTICUNO
ZAPDOS MOLTRES DRATINI DRAGONAIR DRAGONITE MEWTWO MEW
""").split()

# Battle-relevant item ids (pret include/constants/items.h): balls 1-12, medicines 13-25.
ITEM_NAMES = {
    1: "master_ball", 2: "ultra_ball", 3: "great_ball", 4: "poke_ball", 5: "safari_ball",
    6: "net_ball", 7: "dive_ball", 8: "nest_ball", 9: "repeat_ball", 10: "timer_ball",
    11: "luxury_ball", 12: "premier_ball",
    13: "potion", 14: "antidote", 15: "burn_heal", 16: "ice_heal", 17: "awakening",
    18: "parlyz_heal", 19: "full_restore", 20: "max_potion", 21: "hyper_potion",
    22: "super_potion", 23: "full_heal", 24: "revive", 25: "max_revive",
}

# Game-agnostic bag roles: name -> (role, strength); a higher strength is the better pick.
# "catch" strength ranks balls (master first); "heal_hp" is roughly the HP restored;
# "cure_status" ranks all-purpose cures above single-status ones.
ITEM_ROLES = {
    "master_ball": ("catch", 12), "ultra_ball": ("catch", 11), "great_ball": ("catch", 10),
    "poke_ball": ("catch", 9), "safari_ball": ("catch", 8), "net_ball": ("catch", 7),
    "dive_ball": ("catch", 6), "nest_ball": ("catch", 5), "repeat_ball": ("catch", 4),
    "timer_ball": ("catch", 3), "luxury_ball": ("catch", 2), "premier_ball": ("catch", 1),
    "potion": ("heal_hp", 20), "super_potion": ("heal_hp", 50), "hyper_potion": ("heal_hp", 200),
    "max_potion": ("heal_hp", 999), "full_restore": ("heal_hp", 1000),
    "antidote": ("cure_status", 1), "burn_heal": ("cure_status", 1), "ice_heal": ("cure_status", 1),
    "awakening": ("cure_status", 1), "parlyz_heal": ("cure_status", 1), "full_heal": ("cure_status", 2),
}


def species_name(species: int) -> str:
    return SPECIES_NAMES[species] if 0 <= species < len(SPECIES_NAMES) else f"#{species}"


def item_name(item_id: int) -> str:
    return ITEM_NAMES.get(item_id, f"item_{item_id}")


def type_name(type_id: int) -> str:
    return TYPE_NAMES[type_id] if 0 <= type_id < len(TYPE_NAMES) else f"type_{type_id}"


def effectiveness(move_type: int, defender_types: list[int]) -> float:
    """The Gen III damage multiplier of a move of `move_type` against a defender's types."""
    multiplier = 1.0
    for defender_type in defender_types:
        multiplier *= TYPE_CHART.get(move_type, {}).get(defender_type, 1.0)
    return multiplier


def effectiveness_hint(multiplier: float) -> str:
    if multiplier == 0:
        return "immune"
    if multiplier > 1:
        return "super_effective"
    if multiplier < 1:
        return "not_very_effective"
    return "neutral"


def decode_status(status1: int) -> list[str]:
    """The major status conditions in a battler's status1 word, in bit order."""
    conditions = []
    if status1 & sym.STATUS1_SLEEP:
        conditions.append("sleep")
    if status1 & sym.STATUS1_TOXIC:
        conditions.append("badly_poisoned")
    elif status1 & sym.STATUS1_POISON:
        conditions.append("poison")
    if status1 & sym.STATUS1_BURN:
        conditions.append("burn")
    if status1 & sym.STATUS1_FREEZE:
        conditions.append("freeze")
    if status1 & sym.STATUS1_PARALYSIS:
        conditions.append("paralysis")
    return conditions


class BattleDecoder:
    """Reads gBattleMons and SaveBlock1's bag into structured dicts."""

    def __init__(self, read: Read, symbols: sym.Symbols) -> None:
        self._read = read
        self._symbols = symbols

    def move(self, move_id: int) -> dict[str, Any]:
        """A move's entry in the ROM's tables."""
        record = self._symbols.battle_moves + move_id * sym.MOVE_SIZE
        name = decode(self._read(self._symbols.move_names + move_id * sym.MOVE_NAME_SIZE, sym.MOVE_NAME_SIZE))
        return {"id": name.lower(), "name": name, "type": self._u8(record + sym.MOVE_TYPE), "power": self._u8(record + sym.MOVE_POWER), "pp": self._u8(record + sym.MOVE_PP)}

    def battler(self, index: int) -> dict[str, Any]:
        """One gBattleMons block: species, level, HP, status, types, and moves with PP."""
        base = self._symbols.battle_mons + index * sym.BATTLER_SIZE
        species = self._u16(base + sym.BM_SPECIES)
        hp, max_hp = self._u16(base + sym.BM_HP), self._u16(base + sym.BM_MAX_HP)
        type1, type2 = self._u8(base + sym.BM_TYPE1), self._u8(base + sym.BM_TYPE2)
        types = [type1] if type2 == type1 else [type1, type2]
        moves = []
        for slot in range(4):
            move_id = self._u16(base + sym.BM_MOVES + slot * 2)
            if move_id == 0:
                continue
            moves.append({**self.move(move_id), "pp": self._u8(base + sym.BM_PP + slot)})
        return {
            "species": species,
            "name": species_name(species),
            "level": self._u8(base + sym.BM_LEVEL),
            "hp": hp,
            "max_hp": max_hp,
            "hp_pct": round(hp * 100 / max_hp, 1) if max_hp else 0.0,
            "status": decode_status(self._u32(base + sym.BM_STATUS1)),
            "types": types,
            "type_names": [type_name(t) for t in types],
            "moves": moves,
        }

    def battle(self) -> dict[str, Any]:
        """Both battlers (0 ours, 1 the opponent), each of our moves annotated against the opponent."""
        active, opponent = self.battler(0), self.battler(1)
        for move in active["moves"]:
            multiplier = effectiveness(move["type"], opponent["types"])
            move["effectiveness"] = multiplier
            move["hint"] = effectiveness_hint(multiplier)
        return {"active": active, "opponent": opponent}

    def inventory(self, save_block1: int, save_block2: int) -> dict[str, list[dict[str, Any]]]:
        """The bag's pockets: each a list of {"id", "name", "count", "role"?, "strength"?} for the slots that hold something."""
        key = self._u16(save_block2 + sym.SB2_ENCRYPTION_KEY)
        pockets: dict[str, list[dict[str, Any]]] = {}
        for name, (offset, count) in sym.SB1_BAG_POCKETS.items():
            base = save_block1 + offset
            slots = []
            for slot in range(count):
                item_id, quantity = struct.unpack_from("<HH", self._read(base + slot * sym.ITEM_SLOT_SIZE, sym.ITEM_SLOT_SIZE))
                if item_id:
                    item = item_name(item_id)
                    entry = {"id": item_id, "name": item, "count": quantity ^ key}
                    if item in ITEM_ROLES:
                        entry["role"], entry["strength"] = ITEM_ROLES[item]
                    slots.append(entry)
            pockets[name] = slots
        return pockets

    def _u8(self, address: int) -> int:
        return self._read(address, 1)[0]

    def _u16(self, address: int) -> int:
        return struct.unpack("<H", self._read(address, 2))[0]

    def _u32(self, address: int) -> int:
        return struct.unpack("<I", self._read(address, 4))[0]
