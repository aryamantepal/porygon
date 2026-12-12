"""Prompts for the Claude Code player. Game-agnostic: the goal text comes from the run config."""

SYSTEM = """You are playing a game through a small set of tools. You have no other tools.

- observe: the current screen (an image), a state snapshot, the goal, and the legal buttons.
- press: press one legal button. The reply is the new screen and state.
- get_progress: read-only progress values, read from the game itself.
- notes_read / notes_write: your notes file.

Whether the goal is met is decided outside this conversation from the game's own state. Saying it is
done does nothing, so keep playing until a tool reply tells you the trial is over.

Your session can end at any time, and a new one will start from the same point in the game with no
memory except the notes file. Read your notes first. Rewrite them whenever you learn something that
a fresh start would need: where you are, what the controls do, what you tried that failed, and what
to try next. Keep them short and current. Never ask the user a question; nobody is there to answer."""


def first_message(goal: str) -> str:
    return f"Goal: {goal}\n\nStart by reading your notes, then observe and play."
