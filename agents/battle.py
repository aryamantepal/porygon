"""Deterministic battle decisions from the role snapshot (environments/roles.py).

Code decides when the rules and the decoded state decide it: the move with the
highest grounded value (effectiveness against the opponent times power), a bag
item when the bag holds one worth using, and never a move with no uses left.
A model can still choose among the rest; these helpers are the grounded
default and fallback, so a battle never comes down to a random button press.
Everything here reads only snapshot fields — no game, no emulator.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

HEAL_BELOW_PCT = 25.0  # use a healing item when the active Pokémon is below this HP%


def _items(inventory: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """The bag as a flat list of {"pocket", "id", "name", "count", "role"?, "strength"?}."""
    out = []
    if not isinstance(inventory, Mapping):
        return out
    pockets = inventory.get("pockets", inventory)
    if not isinstance(pockets, Mapping):
        return out
    for pocket, slots in pockets.items():
        if not isinstance(slots, list):
            continue
        for slot in slots:
            if isinstance(slot, Mapping) and slot.get("name"):
                out.append({"pocket": pocket, **slot})
    return out


def _of_role(items: list[dict[str, Any]], role: str) -> list[dict[str, Any]]:
    """Items tagged with `role` by the adapter, strongest first (ties keep bag order)."""
    return sorted((i for i in items if i.get("role") == role), key=lambda i: -(i.get("strength") or 0))


def _usable(options: list[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [option for option in options if option.get("uses_left") is None or option["uses_left"] > 0]


def move_value(option: Mapping[str, Any], opponent: Mapping[str, Any]) -> float:
    """Grounded damage estimate: effectiveness against the opponent's types times power."""
    if option.get("kind") != "attack":
        return 0.0
    effectiveness = option.get("effectiveness")
    return (effectiveness if effectiveness is not None else 1.0) * (option.get("power") or 0)


def best_move(battle: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The usable move with the highest grounded value (ties keep menu order)."""
    attacks = [o for o in _usable(battle.get("options", [])) if o.get("kind") in ("attack", "status")]
    if not attacks:
        return None
    opponent = battle.get("opponent", {})
    return max(attacks, key=lambda o: (move_value(o, opponent), o.get("uses_left") or 0))


def plan_item(battle: Mapping[str, Any], inventory: Mapping[str, Any] | None, goal: str = "defeat") -> dict[str, Any] | None:
    """The bag item worth using now: a catch item when catching, a status cure when afflicted, an HP heal when badly hurt."""
    items = [i for i in _items(inventory) if i.get("count", 0) > 0]
    if not items:
        return None
    opponent = battle.get("opponent", {})
    if goal == "catch" and opponent.get("catchable", True):
        balls = _of_role(items, "catch")
        if balls:
            return balls[0]
    active = battle.get("active", {})
    status = active.get("status") or []
    if status:
        cures = _of_role(items, "cure_status")
        if cures:
            return cures[0]
    hp_pct = active.get("hp_pct")
    if hp_pct is not None and hp_pct <= HEAL_BELOW_PCT:
        heals = _of_role(items, "heal_hp")
        if heals:
            return heals[0]
    return None


def choose_option(battle: Mapping[str, Any], goal: str = "defeat", inventory: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """A deterministic, grounded choice: {"option", "keys", "why", "item"?}.

    `option` None means no menu choice is grounded; the caller confirms. `keys`
    are the adapter's own keys for the option when it gave them.
    """
    options = battle.get("options", [])
    if not options:
        return {"option": None, "keys": [], "why": "no menu is open"}
    usable = _usable(options)
    opponent = battle.get("opponent", {})
    bag = next((o for o in usable if o.get("kind") in ("item", "catch")), None)
    item = plan_item(battle, inventory, goal)
    if item and bag:
        return {"option": bag["id"], "keys": list(bag.get("keys") or []), "item": item["name"], "why": f"use {item['name']} from the bag"}
    if goal == "catch":
        # never pick an attack that could knock out the Pokémon we are catching
        pool = [o for o in usable if o.get("kind") != "attack" or (o.get("power") or 0) < opponent.get("hp", 0)] or usable
    else:
        pool = usable
    move = best_move({"options": pool, "opponent": opponent})
    if move:
        value = move_value(move, opponent)
        return {"option": move["id"], "keys": list(move.get("keys") or []), "why": f"{move['id']} has the highest grounded value ({value:g})"}
    if usable:
        first = usable[0]
        return {"option": first["id"], "keys": list(first.get("keys") or []), "why": f"only usable option: {first['id']}"}
    return {"option": None, "keys": [], "why": "no option has uses left"}
