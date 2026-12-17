"""Battle specialist: code enforces invariants, the model picks among what is left.

Invariants (from the write-up):
- never pick an option with no uses left
- when the intention is to catch, never pick an attack that could knock the
  opponent out

The model then chooses among the remaining options. If only one remains, no
model call is made.

One rule is ours: when no move with uses left can do damage (`spent`), the bag is
ruled out. Its contents are not on the menu, so a model hoping for something in it
picks it again and again. Using up the other moves leads to the game's fallback attack.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from agents.harness import tools


def spent(battle: Mapping[str, Any], goal: str) -> bool:
    """Whether a menu is open and no move with uses left on it can do damage, with nothing to catch instead."""
    if goal == "catch" and battle.get("opponent", {}).get("catchable", True):
        return False
    moves = [option for option in battle.get("options", []) if option.get("kind") in ("attack", "status")]
    return bool(moves) and not any(
        move["kind"] == "attack" and move.get("uses_left") != 0 and move.get("effectiveness") != 0 for move in moves
    )


def allowed_options(battle: Mapping[str, Any], goal: str, *, spent: bool = False) -> tuple[list[dict], list[str]]:
    """Options the rules allow, and why each removed option was removed."""
    opponent = battle.get("opponent", {})
    hp = opponent.get("hp")
    allowed, removed = [], []
    for option in battle.get("options", []):
        if option.get("uses_left") is not None and option["uses_left"] <= 0:
            removed.append(f"{option['id']}: no uses left")
        elif spent and option.get("kind") == "item":
            removed.append(f"{option['id']}: it does no damage, and what is in it is not shown")
        elif goal == "catch" and option.get("kind") == "attack" and hp is not None and option.get("power", 0) >= hp:
            removed.append(f"{option['id']}: could knock out the opponent we are catching")
        elif goal == "catch" and option.get("kind") == "flee":
            removed.append(f"{option['id']}: fleeing gives up the catch")
        else:
            allowed.append(dict(option))
    return allowed, removed


def option_keys(option: Mapping[str, Any]) -> list[str] | None:
    """Keys the adapter says choose this option from the screen, if it gave them."""
    keys = option.get("keys")
    return list(keys) if isinstance(keys, list) and keys else None


def option_index(battle: Mapping[str, Any], option_id: str) -> int:
    ids = [option["id"] for option in battle.get("options", [])]
    return ids.index(option_id)


def option_steps(battle: Mapping[str, Any], option: Mapping[str, Any], keys: Mapping[str, str]) -> tools.Step:
    """The presses that choose `option`: the adapter's own when it gave them (across every screen of a switch), else a walk down the list."""
    given = option_keys(option)
    if given and option.get("kind") == "switch":
        return tools.switch_member(battle, option["id"], keys)
    if given:
        return tools.press_sequence(given)
    return tools.pick_option(battle.get("cursor", 0), option_index(battle, option["id"]), keys)


def learn_prompt(learn: Mapping[str, Any]) -> str:
    """The question to answer when a new move needs a known one's place."""
    moves = [{k: v for k, v in option.items() if k not in ("keys", "kind")} for option in learn["options"] if option.get("kind") == "forget"]
    return "\n".join(
        [
            f"New move: {learn.get('new', {})}",
            "Known moves, any of which can be forgotten for it:",
            *[f"- {move}" for move in moves],
            'Reply with JSON: {"why": "<one sentence>", "option": "<id of the move to forget, or skip to not learn the new move>"}',
        ]
    )


def _fighter_lines(battle: Mapping[str, Any], allowed: Sequence[Mapping[str, Any]]) -> list[str]:
    """What a switch is weighed against: the fighter that is out, and the game's question. Nothing when no switch is on offer."""
    if not any(option.get("kind") == "switch" for option in allowed):
        return []
    return [f"Your fighter now: {battle.get('active', {})}", *([f"On screen: {battle['message']}"] if battle.get("message") else [])]


def choose_prompt(battle: Mapping[str, Any], allowed: Sequence[Mapping[str, Any]], goal: str, removed: Sequence[str]) -> str:
    lines = [
        f"Battle goal: {goal}",
        *_fighter_lines(battle, allowed),
        f"Opponent: {battle.get('opponent', {})}",
        "Options you may choose:",
        *[f"- {option}" for option in allowed],
    ]
    if removed:
        lines += ["Ruled out by the harness:", *[f"- {reason}" for reason in removed]]
    lines.append('Reply with JSON: {"why": "<one sentence>", "option": "<option id>"}')
    return "\n".join(lines)
