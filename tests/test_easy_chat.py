"""The Easy Chat word editor from the first-badge Opus run, against the Crystal harness.

Trial 1 of `opus-chain3-viridian-fix` sat in the profile editor from step 2991 on: the adapter called
it "busy", so the harness waited, and the one press it tried (B) only opened and closed the "Quit
editing?" prompt. Adapter 10 describes the editor as a menu with an explicit exit (B, UP, A) and the
prompt as a yes/no whose YES leaves. `Editor` plays those screens with no model that could help.
"""

from __future__ import annotations

import struct
from pathlib import Path

from agents.harness import CrystalHarness
from agents.models import ScriptedModel
from environments.pokemon_firered import FireRedConfig, FireRedEnv
from environments.pokemon_firered import symbols as sym
from environments.protocol import Observation, ObservationMode, Press
from tests.fake_gba import SYMBOLS, FakeGBA

LEGAL = [Press(k) for k in ("UP", "DOWN", "LEFT", "RIGHT", "A", "B", "WAIT")]
CONTROLS = {"up": "UP", "down": "DOWN", "left": "LEFT", "right": "RIGHT", "confirm": "A", "cancel": "B", "wait": "WAIT"}
ROOM = {"map": "6.5", "position": [12, 2], "grid": ["#####", "#...#", "#####"], "places": [], "controls": CONTROLS}
EDITOR = {"name": "easy_chat", "prompt": "The word editor (a phrase-writing screen)", "options": ["QUIT"], "cursor": 0, "exit": 0, "exit_keys": ["B", "UP", "A"]}


class Editor:
    """B opens the quit prompt (cursor on NO), B again closes it, UP moves to YES, A on YES leaves."""

    def __init__(self, prompt_open: bool = False) -> None:
        self.screen, self.cursor = ("prompt" if prompt_open else "editor"), 1

    def observe(self) -> Observation:
        if self.screen == "left":
            return Observation(ObservationMode.STRUCTURED, 0, None, {**ROOM, "context": "overworld"})
        menu = EDITOR if self.screen == "editor" else {"name": "easy_chat_quit", "prompt": "Quit the word editor?", "options": ["YES", "NO"], "cursor": self.cursor, "exit": 0}
        return Observation(ObservationMode.STRUCTURED, 0, None, {**ROOM, "context": "menu", "menu": menu})

    def step(self, key: str) -> None:
        if self.screen == "editor" and key == "B":
            self.screen, self.cursor = "prompt", 1
        elif self.screen == "prompt":
            if key == "B":
                self.screen = "editor"
            elif key in ("UP", "DOWN"):
                self.cursor = 0 if key == "UP" else 1
            elif key == "A" and self.cursor == 0:
                self.screen = "left"
            elif key == "A":
                self.screen = "editor"


def leave(env: Editor, limit: int = 20):
    """Run the harness against `env`; return its decisions and the model calls it made."""
    calls = []

    def reply(messages):
        calls.append(messages[0].content)
        return '{"why": "x", "option": 0}'

    harness = CrystalHarness(ScriptedModel(reply))
    harness.start_trial("Find the gym in the third town and beat the leader for the first badge.")
    decisions = []
    for _ in range(limit):
        decision = harness.decide(env.observe(), LEGAL)
        decisions.append(decision)
        env.step(decision.action.key)
        if env.screen == "left":
            break
    return decisions, calls


def test_the_harness_takes_the_editors_exit_without_asking_the_model():
    env = Editor()
    decisions, calls = leave(env)
    assert env.screen == "left"
    assert [d.action.key for d in decisions] == ["B", "UP", "A"]
    assert calls == []


def test_the_harness_finishes_a_quit_prompt_already_open():
    env = Editor(prompt_open=True)
    decisions, _ = leave(env)
    assert env.screen == "left"
    assert [d.action.key for d in decisions] == ["UP", "A"]


SCREEN = 0x02006DAC  # where the fake lays out the editor's screen struct


def editor_memory(prompt_state: int = 0, yes_no: tuple[int, int, int] = (0, 0, 0)) -> FakeGBA:
    """Memory with the word editor open: its callback, its run task, its screen struct, and the yes/no cursor bytes."""
    fake = FakeGBA(Path("unused.gba"))
    fake.poke(SYMBOLS.main_callback2, struct.pack("<I", SYMBOLS.cb2_easy_chat))
    task = bytearray(sym.TASK_SIZE)
    struct.pack_into("<I", task, 0, SYMBOLS.task_easy_chat)
    task[sym.TASK_ACTIVE] = 1
    fake.poke(SYMBOLS.tasks, bytes(task))
    fake.poke(SYMBOLS.easy_chat_screen, struct.pack("<I", SCREEN))
    fake.poke(SCREEN + sym.EASY_CHAT_PROMPT_STATE, bytes([prompt_state]))
    fake.poke(SYMBOLS.yes_no_cursor, bytes(yes_no))
    return fake


def menu_of(fake: FakeGBA, tmp_path: Path) -> dict:
    state = tmp_path / "start.state"
    env = FireRedEnv(FireRedConfig(rom_path=Path("unused.gba"), initial_state=state, mode=ObservationMode.STRUCTURED), make_emulator=lambda _: fake)
    env.save(state)
    snapshot = env.observe().state
    assert snapshot["context"] == "menu"
    return snapshot["menu"]


def test_a_yes_no_byte_left_by_an_earlier_prompt_does_not_make_a_quit_prompt(tmp_path):
    """sMenu keeps the last prompt's bytes (cursor, 0, 1) after it closes; the editor with no prompt of its own is not a quit prompt."""
    menu = menu_of(editor_memory(prompt_state=0, yes_no=(1, 0, 1)), tmp_path)
    assert menu["name"] == "easy_chat"
    assert menu["exit_keys"] == ["B", "UP", "A"]


def test_the_editors_own_state_says_which_prompt_is_up(tmp_path):
    quit_menu = menu_of(editor_memory(prompt_state=sym.EASY_CHAT_QUIT_STATE, yes_no=(1, 0, 1)), tmp_path)
    assert quit_menu == {"name": "easy_chat_quit", "prompt": "Quit the word editor?", "options": ["YES", "NO"], "cursor": 1, "exit": 0}
    confirm = menu_of(editor_memory(prompt_state=sym.EASY_CHAT_CONFIRM_STATE, yes_no=(0, 0, 1)), tmp_path)
    assert confirm["name"] == "easy_chat_confirm" and confirm["cursor"] == 0 and confirm["exit"] == 0


def test_a_null_screen_pointer_reads_as_no_prompt(tmp_path):
    fake = editor_memory(prompt_state=sym.EASY_CHAT_QUIT_STATE, yes_no=(1, 0, 1))
    fake.poke(SYMBOLS.easy_chat_screen, struct.pack("<I", 0))
    assert menu_of(fake, tmp_path)["name"] == "easy_chat"
