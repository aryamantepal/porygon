"""A stand-in for the `claude` executable: acts as an MCP client against the config it is given.

Tests never run the real `claude`. This script reads FAKE_CLAUDE_DIR/script.json, a list with one entry
per session: {"steps": [...], "cost": 0.3}. A step is ["observe"], ["press", "RIGHT"], ["get_progress"],
["notes_read"], ["notes_write", "text"], or ["sleep", seconds]. Every tool reply is appended to
FAKE_CLAUDE_DIR/replies.jsonl, and the arguments and stdin of each session to argv.jsonl.
It stops early when a reply says the trial or session is over, then prints claude's JSON result.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

directory = Path(os.environ["FAKE_CLAUDE_DIR"])
args = sys.argv[1:]
count_file = directory / "count"
index = int(count_file.read_text()) if count_file.exists() else 0
count_file.write_text(str(index + 1))
script = json.loads((directory / "script.json").read_text())
session = script[min(index, len(script) - 1)]
with (directory / "argv.jsonl").open("a") as log:
    log.write(json.dumps({"argv": args, "stdin": sys.stdin.read()}) + "\n")

server = json.loads(Path(args[args.index("--mcp-config") + 1]).read_text())["mcpServers"]["game"]
proc = subprocess.Popen([server["command"], *server["args"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
counter = iter(range(1, 10_000))


def rpc(method, params=None):
    ident = next(counter)
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": ident, "method": method, "params": params or {}}) + "\n")
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())["result"]


rpc("initialize", {"protocolVersion": "2024-11-05"})
tools = [t["name"] for t in rpc("tools/list")["tools"]]
with (directory / "tools.json").open("w") as handle:
    handle.write(json.dumps(tools))
for step in session["steps"]:
    name, *rest = step
    if name == "sleep":
        time.sleep(rest[0])
        continue
    arguments = {"press": {"button": rest[0]} if rest else {}, "notes_write": {"text": rest[0]} if rest else {}}.get(name, {})
    reply = rpc("tools/call", {"name": name, "arguments": arguments})
    text = " ".join(part["text"] for part in reply["content"] if part["type"] == "text")
    with (directory / "replies.jsonl").open("a") as log:
        log.write(json.dumps({"session": index + 1, "tool": name, "error": reply["isError"], "text": text, "images": sum(p["type"] == "image" for p in reply["content"])}) + "\n")
    if "trial is over" in text or "Session limit" in text:
        break
proc.stdin.close()
print(json.dumps({"type": "result", "is_error": False, "result": "done", "total_cost_usd": session.get("cost", 0.0), "usage": {"input_tokens": 10, "output_tokens": 5}}))
