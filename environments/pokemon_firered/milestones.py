"""The FireRed milestone chain as (name, check) pairs over `FireRedEnv.ram_state()` snapshots.

The adapter owns the game content; a runner wraps the pairs in evaluation's game-agnostic `Milestone`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

# The FireRed chain, Starter -> Oak's Parcel -> Brock -> Mt. Moon -> Misty -> Surge.
# Badge bit i is badge i in the adapter's badge list (Brock 0, Misty 1, Surge 2).
# Mt. Moon is map group 1, maps 1-3 (1F/B1F/B2F; 1.0 is Viridian Forest) in
# pret/pokefirered's map groups — the same numbering experiments/saves.md records.
MT_MOON_MAPS = frozenset({(1, 1), (1, 2), (1, 3)})

FIRERED_MILESTONES: tuple[tuple[str, Callable[[Mapping[str, Any]], bool]], ...] = (
    ("starter", lambda s: bool(s["events"]["got_starter"]) or len(s["party"]) > 0),
    ("oaks_parcel", lambda s: bool(s["events"]["got_pokedex"])),
    ("brock", lambda s: bool(s["badges"] & 0b001)),
    ("mt_moon", lambda s: (s["map"][0], s["map"][1]) in MT_MOON_MAPS),
    ("misty", lambda s: bool(s["badges"] & 0b010)),
    ("surge", lambda s: bool(s["badges"] & 0b100)),
)
