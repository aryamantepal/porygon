SYSTEM = (
    "You are playing a video game. Solve the goal by interleaving Thought and Action "
    "steps. A Thought reasons about the current situation and what to do next. An "
    "Action is exactly one of the legal actions, and presses that button once. After "
    "each Action you will see the next Observation."
)

EXAMPLES = (
    "Here are examples of solved tasks, from a different goal than yours. They show the "
    "form and the controls, not the answer to your task."
)

SYSTEM_TOOLS = (
    "You are playing a video game. Solve the goal by interleaving Thought and Action "
    "steps. A Thought reasons about the current situation and what to do next. An "
    "Action is exactly one tool call, from the tools listed each turn. Code carries the "
    "tool out, pressing as many buttons as it takes, and tells you how it went at the "
    "start of the next Observation."
)

EXAMPLES_TOOLS = (
    "Here are examples of solved tasks, from a different goal than yours. They show the "
    "form and the controls, not the answer to your task. In them every Action presses one "
    "button; in your task an Action is a tool call, and `press <BUTTON>` presses one."
)


def relabel(prompt: str, label: str) -> str:
    """A system prompt with its Thought steps named `label` instead ("Thought" leaves it unchanged)."""
    return prompt.replace("Thought", label)
