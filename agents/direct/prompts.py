SYSTEM = (
    "You are playing a video game. Each turn you see the current game snapshot "
    "and choose exactly one button to press next."
)

EXAMPLES = "Here are examples of good decisions, from a different task than yours. They show the form and the controls, not the answer to your task."

# The frame-only player's prompt. Its training records are built from these too (training/vlm_data.py), so
# play and training ask the same question.
FRAME_SYSTEM = (
    "You play a Game Boy Advance game by looking at its screen. Each turn you get the current "
    "screen, the goal and the legal actions, and you choose one action."
)
FRAME_ANSWER = "Reply with <answer>ACTION</answer>, where ACTION is one of the legal actions."
