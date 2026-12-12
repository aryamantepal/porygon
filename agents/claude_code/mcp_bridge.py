"""A thin MCP server for Claude Code: five tools, forwarded to the player over a local socket.

Claude Code starts this file as a stdio MCP server (newline-delimited JSON-RPC 2.0).
The bridge holds no game state and no emulator: every `tools/call` is one JSON line
sent to the player's Unix socket, and the reply comes back as one JSON line. The
player owns the environment loop, so a `press` is a decision like any other and the
runner logs it. Standard library only, so Claude Code can run it by file path.

    python mcp_bridge.py --socket /path/to/player.sock
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
from collections.abc import Callable
from typing import Any

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "game"  # tools show up in Claude Code as mcp__game__<tool>


def _tool(name: str, description: str, **properties: dict[str, str]) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {"type": "object", "properties": properties, "required": list(properties)},
    }


TOOLS = [
    _tool("observe", "The current screen as an image, plus the state snapshot, the goal, and the legal buttons."),
    _tool("press", "Press one legal button, then return the new screen and state.", button={"type": "string", "description": "A legal button name, exactly as `observe` lists it."}),
    _tool("get_progress", "Read-only progress values read from the game's memory."),
    _tool("notes_read", "Read your notes file. It is the only thing that survives when a session ends."),
    _tool("notes_write", "Replace your notes file with this text. Write the whole file, not a patch.", text={"type": "string", "description": "The full new contents."}),
]
TOOL_NAMES = [tool["name"] for tool in TOOLS]

# A tool call is (name, arguments) -> {"content": [...], "isError": bool}.
Call = Callable[[str, dict[str, Any]], dict[str, Any]]


def handle(message: dict[str, Any], call: Call) -> dict[str, Any] | None:
    """The JSON-RPC response for one request, or None for a notification."""
    method, ident = message.get("method"), message.get("id")
    if ident is None:  # notifications/initialized and friends get no reply
        return None
    if method == "initialize":
        result: dict[str, Any] = {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": SERVER_NAME, "version": "1"},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        params = message.get("params") or {}
        if params.get("name") not in TOOL_NAMES:
            return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32602, "message": f"unknown tool {params.get('name')!r}"}}
        result = call(params["name"], params.get("arguments") or {})
    else:
        return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": f"method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": ident, "result": result}


def _forward_over(path: str) -> Call:
    """Send each call to the player's socket. Connects on first use, so `tools/list` needs no player."""
    state: dict[str, Any] = {}

    def call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if "file" not in state:
            sock = socket.socket(socket.AF_UNIX)
            sock.connect(path)
            state["file"] = sock.makefile("rw", encoding="utf-8", newline="\n")
        state["file"].write(json.dumps({"tool": name, "args": arguments}) + "\n")
        state["file"].flush()
        line = state["file"].readline()
        if not line:  # the player went away: tell the model instead of crashing the server
            return {"content": [{"type": "text", "text": "The game is no longer running. Stop."}], "isError": True}
        return json.loads(line)

    return call


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    call = _forward_over(parser.parse_args().socket)
    for line in sys.stdin:
        if line.strip():
            response = handle(json.loads(line), call)
            if response is not None:
                print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
