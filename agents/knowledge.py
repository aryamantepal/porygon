"""Read-only game knowledge for every agent: one backbone file, one rendering.

A backbone (`agents/harness/memory.py`: nodes, edges, recipes; written ahead of time or generated
from a brief) is the same data the Crystal harness reads as "What you know". The other agents read it
through this module and cannot write to it. It wraps `KnowledgeGraph` with no path and no retrieval
policy, so it never saves anything and notes cannot be attached. The harness keeps its own note tool.

`show(query)` picks nodes, their edges, and recipes by the graph's word overlap with the query (the
caller passes the goal plus the situation text it already has) and renders them as a short section.
The text is deterministic: the same backbone and query give the same bytes. Two caps keep a prompt
inside a small model's window: `nodes` (the most relevant nodes shown) and `max_chars` (the whole
section). When the section is too long, items are dropped, never cut in half, in this order of
priority: nodes (most relevant first), recipes, then links. When no node or recipe is relevant the
section is empty and the caller leaves it out of its prompt.

The game is data here: nothing in this file knows which game the backbone describes.
"""

from __future__ import annotations

import re

from dataclasses import dataclass
from typing import Any

from agents.harness.memory import KnowledgeGraph

DEFAULT_NODES = 6
DEFAULT_CHARS = 2000
HEADER = "What you know:"


@dataclass(frozen=True)
class Shown:
    """One rendering: the section's lines and which backbone entries they came from."""

    body: str = ""
    nodes: tuple[str, ...] = ()
    recipes: tuple[str, ...] = ()
    edges: tuple[tuple[str, str, str], ...] = ()

    @property
    def text(self) -> str:
        """The section with its header, or "" when nothing is relevant."""
        return f"{HEADER}\n{self.body}" if self.body else ""

    def event(self) -> dict[str, Any]:
        """What the trace records for a decision: the entries shown, by id."""
        return {"nodes": list(self.nodes), "recipes": list(self.recipes), "edges": [list(edge) for edge in self.edges], "chars": len(self.text)}


class Knowledge:
    def __init__(self, backbone: dict[str, Any], *, nodes: int = DEFAULT_NODES, max_chars: int = DEFAULT_CHARS) -> None:
        self._graph = KnowledgeGraph(backbone)  # no path, no policy: nothing is saved or retrieved by score
        self.nodes = nodes
        self.max_chars = max_chars

    def show(self, *parts: str) -> Shown:
        found = self._graph.relevant(_content_words(" ".join(parts)), limit=self.nodes)
        picked, recipes, edges = found["nodes"], found["recipes"], found["edges"]
        budget = self.max_chars - len(HEADER) - 1
        used = 0
        node_lines: list[tuple[str, str]] = []
        recipe_lines: list[tuple[str, str]] = []
        for node_id, node in picked.items():
            line = f"- {node_id} ({node['role']}): {node['about']}"
            if used + len(line) + 1 <= budget:
                node_lines.append((node_id, line))
                used += len(line) + 1
        for name, text in recipes.items():
            line = f"- how-to {name.replace('_', ' ')}: {text}"
            if used + len(line) + 1 <= budget:
                recipe_lines.append((name, line))
                used += len(line) + 1
        links: list[tuple[str, str, str]] = []
        prefix = "Links: "
        for edge in edges:
            piece = " ".join(edge)
            cost = len(piece) + 2 + (len(prefix) + 1 if not links else 0)  # "; " between pieces, or the prefix and newline for the first
            if used + cost <= budget:
                links.append(edge)
                used += cost
        lines = [line for _, line in node_lines]
        if links:
            lines.append(prefix + "; ".join(" ".join(edge) for edge in links))
        lines += [line for _, line in recipe_lines]
        return Shown("\n".join(lines), tuple(n for n, _ in node_lines), tuple(n for n, _ in recipe_lines), tuple(links))


# Relevance is word overlap, so a query word like "the" would match nearly every node.
# Only content words go into the query.
STOPWORDS = frozenset(
    "a an the and or but if of to in on at by for with from into onto out up down over under is are was were be been "
    "being it its this that these those you your yours i me my we our they them their he she his her as so not no do "
    "does did have has had can will would should could may might must there here then than what which who whom when "
    "where why how all any each every some such only own same very just also".split()
)


def _content_words(text: str) -> str:
    return " ".join(word for word in re.findall(r"[a-z0-9]+", text.lower().replace("_", " ")) if word not in STOPWORDS)
