"""Yugam MCP server: speak JSON-RPC to it the way an MCP client does."""
import json
import os
import subprocess
import sys

from yugam.harness import build
from yugam.mcp_server import YugamMCP


def _rpc(srv, mid, method, params=None):
    r = srv.handle({"jsonrpc": "2.0", "id": mid, "method": method, "params": params or {}})
    assert "error" not in r, r
    return r["result"]


def test_mcp_tools_pick_place_verify():
    h = build("arm6", seed=0, quiet=True, log=False, record=False, vision="mock", memory="off")
    srv = YugamMCP(h)
    init = _rpc(srv, 1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                         "clientInfo": {"name": "test", "version": "0"}})
    assert init["capabilities"]["tools"] and init["serverInfo"]["name"] == "yugam"
    assert srv.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    names = {t["name"] for t in _rpc(srv, 2, "tools/list")["tools"]}
    assert {"look", "pick", "place", "verify", "camera_image"} <= names
    img = _rpc(srv, 3, "tools/call", {"name": "camera_image", "arguments": {}})
    assert img["content"][0]["type"] == "image" and len(img["content"][0]["data"]) > 1000
    for mid, (tool, args) in enumerate([("look", {}), ("pick", {"object_name": "red_cube"}),
                                        ("place", {"target": "blue_tray"})], start=4):
        res = _rpc(srv, mid, "tools/call", {"name": tool, "arguments": args})
        assert not res["isError"], res
    v = json.loads(_rpc(srv, 9, "tools/call", {"name": "verify", "arguments": {
        "object_name": "red_cube", "target": "blue_tray"}})["content"][0]["text"])
    assert v["success"] is True
    guard = _rpc(srv, 12, "tools/call", {"name": "move_to", "arguments": {"x": 0.3, "y": 0.0, "z": -0.2}})
    assert guard["isError"] and "safety guard" in guard["content"][0]["text"]
    bad = _rpc(srv, 10, "tools/call", {"name": "nope", "arguments": {}})
    assert bad["isError"]
    assert srv.handle({"jsonrpc": "2.0", "id": 11, "method": "nope"})["error"]["code"] == -32601
    h.close(save_video=False)


def test_mcp_stdio_process_keeps_stdout_clean():
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "look", "arguments": {}}}]
    env = dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"))
    p = subprocess.run([sys.executable, "-m", "yugam", "mcp"], input="\n".join(json.dumps(m) for m in msgs) + "\n",
                       capture_output=True, text=True, timeout=120, env=env)
    lines = [json.loads(x) for x in p.stdout.splitlines() if x.strip()]   # every stdout line must be JSON
    assert [m["id"] for m in lines] == [1, 2], p.stderr[-500:]
    assert not lines[1]["result"]["isError"]
