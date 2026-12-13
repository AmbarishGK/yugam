"""Yugam as an MCP server, so any MCP client (Claude Desktop, Claude Code, others) can drive a sim arm.

    yugam mcp                    # one arm6 in the sim, offline vision stand in
    yugam mcp --arm arm4 --seed 2

Every tool goes through the same skills and safety guard as the built in agent, so a client can
not move the arm outside the limits. There is one extra tool, camera_image, that returns a
camera picture, so the client can look for itself.

This is a small MCP server over stdio (JSON-RPC 2.0, one message per line). It needs no extra
package. Only the protocol goes to stdout; logs go to stderr.
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import sys
from typing import Any, Optional

PROTOCOL_VERSION = "2025-06-18"
SERVER_INFO = {"name": "yugam", "version": "0.1"}
INSTRUCTIONS = (
    "You control one simulated robot arm on a table through Yugam. Start with get_robot_info and look. "
    "Pick and place objects by name (for example red_cube, blue_tray). After a place, call verify: "
    "the camera is the proof, not your own guess. camera_image shows you a picture.")


def _png(rgb) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class YugamMCP:
    """Turns a Yugam harness into MCP tools. handle() takes one JSON-RPC message and returns the reply."""

    def __init__(self, harness):
        self.h = harness
        self.tools = harness.tools

    # --------------------------------------------------------------- tools
    def list_tools(self) -> list[dict]:
        out = [{"name": t.name, "description": t.description, "inputSchema": t.parameters}
               for t in self.tools.tools.values()]
        cams = self.h.robot.backend.camera_names()
        out.append({"name": "camera_image",
                    "description": "Get a picture from one of the arm's cameras. Cameras: " + ", ".join(cams),
                    "inputSchema": {"type": "object", "properties": {
                        "camera": {"type": "string", "description": f"default {cams[0] if cams else 'front'}"}},
                        "required": []}})
        return out

    def call_tool(self, name: str, args: dict) -> dict:
        if name == "camera_image":
            cams = self.h.robot.backend.camera_names()
            cam = (args or {}).get("camera") or ("front" if "front" in cams else cams[0])
            if cam not in cams:
                return {"content": [{"type": "text", "text": f"unknown camera {cam}. Cameras: {cams}"}],
                        "isError": True}
            frame = self.h.robot.backend.read_camera(cam)
            return {"content": [{"type": "image", "data": _png(frame.rgb), "mimeType": "image/png"},
                                {"type": "text", "text": f"camera {cam}, {frame.rgb.shape[1]}x{frame.rgb.shape[0]}"}],
                    "isError": False}
        if name not in self.tools.tools:
            return {"content": [{"type": "text", "text": f"unknown tool {name}"}], "isError": True}
        out = self.tools.call(name, args or {})
        bad = isinstance(out, dict) and out.get("ok") is False
        return {"content": [{"type": "text", "text": json.dumps(out, default=str)}], "isError": bool(bad)}

    # --------------------------------------------------------------- JSON-RPC
    def handle(self, msg: dict) -> Optional[dict]:
        method, mid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if mid is None:                      # a notification, no reply
            return None
        try:
            if method == "initialize":
                result = {"protocolVersion": params.get("protocolVersion") or PROTOCOL_VERSION,
                          "capabilities": {"tools": {"listChanged": False}},
                          "serverInfo": SERVER_INFO, "instructions": INSTRUCTIONS}
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.list_tools()}
            elif method == "tools/call":
                with contextlib.redirect_stdout(sys.stderr):   # keep stdout clean for the protocol
                    result = self.call_tool(params.get("name", ""), params.get("arguments") or {})
            else:
                return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}}
        except Exception as e:  # noqa: BLE001
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": f"{type(e).__name__}: {e}"}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def serve(self, stdin=None, stdout=None):
        stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                reply: Any = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
            else:
                reply = ([r for r in (self.handle(m) for m in msg) if r] or None) if isinstance(msg, list) \
                    else self.handle(msg)
            if reply:
                stdout.write(json.dumps(reply) + "\n")
                stdout.flush()


def main(arm: str = "arm6", seed: int = 0, chaos: float = 0.0, vision: str = "mock", record: bool = False) -> int:
    real_stdout = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):     # nothing but protocol on stdout
        from .harness import build
        h = build(arm, seed=seed, chaos_drop=chaos, vision=vision, record=record, task_name="mcp",
                  quiet=True, memory="off")
    print(f"yugam MCP server ready: {arm}, seed {seed}, {len(h.tools.tools) + 1} tools (stdio)", file=sys.stderr)
    try:
        YugamMCP(h).serve(sys.stdin, real_stdout)
    finally:
        with contextlib.redirect_stdout(sys.stderr):
            h.close(save_video=record)
    return 0
