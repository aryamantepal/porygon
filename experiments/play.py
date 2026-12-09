"""Play an environment by hand, one action per step, from the command line.

    python -m experiments.play <config.json> <session> <ACTION> [<ACTION> ...]
    python -m experiments.play <config.json> <session> --show

Each step restores the session's last state (or `reset()`s on the first
step), observes, applies one legal action, prints the role snapshot and
`get_progress()`, and saves the state again. Several actions in one call are
that many steps, each logged on its own. Every step is appended to
`runs/claude-play/<session>/trajectory.jsonl` with the action, the snapshot
before and after, and the progress. The player sees only the snapshot and the
legal actions, as any agent does; saving and restoring are adapter operations.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from environments.protocol import Press
from experiments.run import make_environment

RUNS = Path("runs/claude-play")
VIEW = (12, 7)  # half-width and half-height of the grid window printed around the player


def render(snapshot: dict[str, Any], progress: dict[str, Any]) -> str:
    """The role snapshot as text: context, dialogue or battle, places, and the grid near the player."""
    lines = [f"context={snapshot.get('context')} map={snapshot.get('map')} position={snapshot.get('position')} facing={snapshot.get('facing')}"]
    if "dialogue" in snapshot:
        lines.append(f"dialogue: {snapshot['dialogue']['text']!r}")
    if "battle" in snapshot:
        lines.append(f"battle: {json.dumps(snapshot['battle'])}")
    if snapshot.get("party"):
        lines.append(f"party: {snapshot['party']}")
    for place in snapshot.get("places", []):
        extra = "".join(f" {key}={place[key]}" for key in ("leads_to", "leads_to_kind") if key in place)
        lines.append(f"  {place['id']:<10} {place['role']:<7} at {place['position']}{extra}")
    grid, (px, py) = snapshot.get("grid", []), snapshot.get("position") or (0, 0)
    marks = {tuple(place["position"]): place["role"][0].upper() for place in snapshot.get("places", [])}
    marks[(px, py)] = "@"
    hx, hy = VIEW
    for y in range(max(0, py - hy), min(len(grid), py + hy + 1)):
        row = "".join(marks.get((x, y), grid[y][x]) for x in range(max(0, px - hx), min(len(grid[y]), px + hx + 1)))
        lines.append(f"  {y:3d} {row}")
    lines.append(f"progress: {json.dumps(progress)}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("session")
    parser.add_argument("actions", nargs="*", help="legal action keys, applied one step each")
    parser.add_argument("--show", action="store_true", help="print the current snapshot without stepping")
    args = parser.parse_args()

    spec = json.loads(args.config.read_text())
    env = make_environment(spec["environment"])
    session = RUNS / args.session
    state_path, log_path = session / "state.state", session / "trajectory.jsonl"
    if state_path.exists():
        env.load(state_path)
    else:
        env.reset()
    legal = {action.key: action for action in env.legal_actions()}
    unknown = [key for key in args.actions if key not in legal]
    if unknown:
        raise SystemExit(f"not legal: {unknown}; legal actions are {sorted(legal)}")

    step = len(log_path.read_text().splitlines()) if log_path.exists() else 0
    before = dict(env.observe().state or {})
    if args.show or not args.actions:
        print(f"step {step} (next)\n{render(before, dict(env.get_progress()))}")
        return
    session.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as log:
        for key in args.actions:
            result = env.step(legal[key])
            after, progress = dict(result.observation.state or {}), dict(env.get_progress())
            env.save(state_path)  # saved before the record, so a stopped call never logs a step the state lacks
            record = {"step": step, "time": time.time(), "config": str(args.config), "action": key, "before": before, "after": after, "progress": progress}
            log.write(json.dumps(record) + "\n")
            log.flush()
            summary = after.get("dialogue", {}).get("text", "")
            print(f"step {step}: {key} -> context={after.get('context')} map={after.get('map')} position={after.get('position')}" + (f" dialogue={summary!r}" if summary else ""))
            step, before = step + 1, after
    print(render(before, progress))


if __name__ == "__main__":
    main()
