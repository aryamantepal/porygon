"""The role snapshot: optional structured-state fields described by role, not by game.

An adapter that fills these lets a harness plan, navigate, and fight without
knowing the game. The harness sees "a door" or "a milestone", never a game's
own names for things. Every field is optional; a player must cope with any of
them missing.

    context    "overworld" | "dialogue" | "menu" | "battle" | "busy"
               what the game is waiting for right now; "busy" means it is not
               taking movement input (a transition, a cutscene, or a menu the
               adapter cannot describe)
    map        an id for the current map; it changes when the player goes through a door
    position   [x, y] of the player on the current map
    facing     "UP" | "DOWN" | "LEFT" | "RIGHT"
    grid       list of equal-length strings, one per row of the current map:
                 "."  walkable     "#"  blocked
               (an adapter may use other characters; `walkable` says which)
    walkable   string of grid characters the player can step on (default ".")
    places     list of {"id", "role", "position", "note"?}, things on the map by role:
                 role "door"       leads elsewhere; "leads_to" names where, and
                                   "leads_to_kind" ("outdoors" | "indoors" | "other"),
                                   when the adapter reports it, says what kind of place
                                   "press", when the door fires only from a key pressed in
                                   a direction while standing on it (stairs, arrow warps),
                                   names that key (an action key)
                 role "person"     someone to talk to (stand next to, face, press the talk key)
                 role "milestone"  something that marks progress
                 role "item"       something to pick up
                 role "object"     something on the map that blocks the way and may
                                   react to the talk key (the adapter cannot tell more)
                 role "trigger"    a walkable tile that starts a script when stepped on
                                   (a guard that stops you), listed while it is armed
               ids are stable within a run so a planner can name them
    dialogue   {"text", "more"?} while context is "dialogue": the text the box shows now, and
               whether more screens of the same message follow (a press pages it)
    menu       {"prompt", "options": [str], "cursor": int, "name"?, "exit"?, "exit_keys"?} while
               context is "menu"; "exit", when the adapter knows it, is the index of the option that
               leaves the menu without choosing anything (NO, quit); "exit_keys", when the way out is
               not a cursor walk to that option, are the action keys that take it ("B", "UP", "A")
    screen     name of the menu open (in the adapter's words) while context is "busy"
               with one the adapter cannot describe further
    events     {id: bool} progress the game itself records (its event flags, read from memory),
               under the adapter's own ids ("parcel_delivered"); a harness may show them and
               notice one turning true, but must not branch on an id. An adapter may be told to
               leave them out, for a run that hides its milestones from the player
    inventory  {pocket name: [{"id", "name", "count"}, ...]} the bag's pockets, each slot
               that holds something (an adapter may use other shapes; the fields a
               harness needs are the item's name and how many it has); a slot may
               also carry "role" ("catch" | "heal_hp" | "cure_status") and "strength"
               (an int; higher is the better pick within a role)
    battle     while context is "battle":
                 {"options": [{"id", "kind", "uses_left"?, "power"?, "keys"?}], "cursor": int,
                  "opponent": {"hp", "max_hp", "catchable"?}}
                 kind is "attack", "status" (a move that does no damage), "catch", "item", "flee",
               "switch" (another party member takes over; it may carry "name", "level", "hp", "max_hp"
               and "moves"), "stay" (keep the fighter that is out, where the game asks), or
               "fallback" (what the game does by itself once no move has uses left; it does damage);
               "keys", when the adapter gives them, are the action keys that choose the option from the screen
               open now. A switch may take several screens: its option keeps its id on each of them, its
               "keys" lead towards it, and "options" is empty while none of them takes input
               "learn_move" (below) is in here when a fight, or what follows it, brings the prompt up
               an adapter may add "menu" (which menu is open, in its own words),
               "cursor" (that menu's cursor slot), "message" (the battle's text
               now) and "input_ready" (whether a press changes the game now;
               false while it draws or plays out, so a press then is lost)
               an adapter may also enrich the fight itself: "active" and "opponent"
               with "species", "name", "level", "hp", "max_hp", "hp_pct", "status",
               "types", and "moves" with "type", "effectiveness", "hint" —
               which let a harness pick a grounded move instead of confirming
               an adapter that cannot yet drive the battle menus may instead fill
                 {"active": {"hp", "max_hp", "level"}, "moves": [{"id", "kind", "power", "uses_left"}],
                  "opponent": {...}}
               which describes the fight without `options`; a harness then cannot
               pick a move and only confirms
    learn_move while the game asks to forget a known move for a new one:
                 {"new": {"id", ...}, "options": [{"id", "kind", "power"?, "uses_left"?, "keys"}]}
               kind is "forget" or "skip" (keep the known moves); "keys" lead from the screen open now
               towards that answer, which may take several screens, and "options" is empty while none
               of them takes input. It sits inside `battle` while context is "battle"; anywhere else
               (a move taught from a menu) context is "menu" and there is no `menu`

Keys the harness uses to act come from `legal_actions()`. The adapter says
which button does what through `controls` (all optional):

    controls   {"up", "down", "left", "right", "confirm", "cancel", "wait"} -> action key
               ("wait" is an action that presses nothing, if the adapter has one)
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

DEFAULT_WALKABLE = "."
DEFAULT_CONTROLS = {
    "up": "UP",
    "down": "DOWN",
    "left": "LEFT",
    "right": "RIGHT",
    "confirm": "A",
    "cancel": "B",
}


def input_locked(state: Mapping[str, Any] | None) -> bool:
    """Whether the snapshot says a press would be lost now: context "busy", or a battle whose
    `input_ready` is false. A snapshot without these fields is never locked."""
    if not state:
        return False
    if state.get("context") == "busy":
        return True
    return state.get("context") == "battle" and (state.get("battle") or {}).get("input_ready") is False
