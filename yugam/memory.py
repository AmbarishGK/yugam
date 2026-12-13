"""Scene memory and episode memory.

Two simple parts, shared by all arms in a run:

* Scene memory: for every object, where it was last seen, by which arm and camera, when,
  how sure we were, and who holds it now. Every look, locate_3d and grasp updates it.
  Objects that the camera cannot see right now (hidden behind an arm, in a gripper) are
  still remembered, with how long ago they were seen.
* Episode memory: every tool call with its result, so an arm can ask "what did I do",
  "what failed last and what fixed it".

At the end of a run a short summary (task, result, failures, what fixed them, where the
objects ended up) is saved to a JSON file. The next run loads it, so the arms can recall
earlier runs. The summary of earlier runs is also put into each arm's prompt in short form.

No model is needed for any of this. It works the same with the offline planners and Nebius.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Optional

QUIET_TOOLS = {"wait_for_message", "team_status", "get_robot_info", "recall", "what_did_i_do",
               "last_failure", "past_runs"}


def _r3(p) -> list:
    return [round(float(x), 3) for x in p]


class Memory:
    def __init__(self, path: Optional[str] = None, clock: Optional[Callable[[], float]] = None,
                 keep_runs: int = 20):
        self.path = Path(path) if path else None
        self.clock = clock or time.monotonic
        self.t0 = self.clock()
        self.keep_runs = keep_runs
        self.objects: dict[str, dict] = {}
        self.actions: list[dict] = []
        self.timeline: list[tuple[int, list[str]]] = []   # (video frame, overlay lines) for the demo video
        self.frame_clock: Optional[Callable[[], int]] = None
        self.past: list[dict] = self._load()
        self.display: Callable = lambda x: x     # turns sim names into the names agents see
        self.reasoning = None   # ReasoningMemory when --reasoning is on

    # ------------------------------------------------------------------ file
    def _load(self) -> list[dict]:
        if not self.path or not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text())
            return list(data.get("runs", []))[-self.keep_runs:]
        except Exception:  # noqa: BLE001  a broken file should never stop a run
            return []

    def save(self):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        data = {}
        if self.path.exists():   # keep other keys (lessons, reviews) even when reasoning is off
            try:
                data = json.loads(self.path.read_text())
            except Exception:  # noqa: BLE001
                data = {}
        data["runs"] = self.past[-self.keep_runs:]
        if self.reasoning is not None:
            data.update(self.reasoning.extra())
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(self.path)

    def now(self) -> float:
        return round(self.clock() - self.t0, 2)

    # ------------------------------------------------------------------ updates
    def observe(self, arm: str, objects: list[dict], camera: Optional[str] = None, how: str = "look"):
        """Store what a camera saw. objects: [{name, position_m, ...}]."""
        t = self.now()
        for o in objects:
            name = o.get("name")
            pos = o.get("position_m")
            if not name or pos is None:
                continue
            if self.reasoning is not None:
                self.reasoning.observed(name, pos, arm)
            prev = self.objects.get(name, {})
            hist = (prev.get("history") or [])[-4:] + [{"t": t, "position_m": _r3(pos), "by": arm}]
            self.objects[name] = {
                "name": name, "position_m": _r3(pos), "seen_by": arm, "camera": camera or o.get("camera") or how,
                "t": t, "confidence": float(o.get("confidence", 0.9)), "held_by": prev.get("held_by"),
                "kind": o.get("kind", prev.get("kind", "")), "history": hist}
        self._snap()

    def set_holders(self, holding: dict, tool_pos: Optional[dict] = None):
        """holding: arm -> object name or None. tool_pos: arm -> gripper position.
        Called after every tool call. A held object moves with the gripper that holds it."""
        changed = False
        held = {obj: arm for arm, obj in holding.items() if obj}
        for obj, arm in held.items():
            if tool_pos and arm in tool_pos and obj in self.objects:
                o = self.objects[obj]
                o.update(position_m=_r3(tool_pos[arm]), seen_by=arm, camera="in its gripper", t=self.now())
        for name, o in self.objects.items():
            new = held.get(name)
            if o.get("held_by") != new:
                o["held_by"] = new
                changed = True
        for name, arm in held.items():
            if name not in self.objects:
                self.objects[name] = {"name": name, "position_m": None, "seen_by": None, "camera": None,
                                      "t": self.now(), "confidence": 0.0, "held_by": arm, "history": []}
                changed = True
        if changed:
            self._snap()

    def record(self, arm: str, tool: str, args: dict, result: dict):
        ok = result.get("success", result.get("ok")) if isinstance(result, dict) else None
        msg = ""
        if isinstance(result, dict):
            msg = str(result.get("message") or result.get("where") or "")[:160]
        self.actions.append({"t": self.now(), "arm": arm, "tool": tool,
                             "args": {k: v for k, v in (args or {}).items() if k != "data"},
                             "ok": ok, "message": msg})

    # ------------------------------------------------------------------ queries (these back the tools)
    def where_was(self, name: str) -> dict:
        o = self.objects.get(name)
        if o:
            out = {"ok": True, "object": name, "last_seen_m": o["position_m"],
                   "seconds_ago": round(self.now() - o["t"], 1), "seen_by": o["seen_by"], "camera": o["camera"],
                   "confidence": round(o["confidence"], 2), "held_by": o["held_by"],
                   "earlier_positions": [h["position_m"] for h in o.get("history", [])[:-1]]}
            if o["held_by"]:
                out["message"] = f"{name} is held by {o['held_by']}, last seen at {o['position_m']}"
            else:
                out["message"] = f"{name} was last seen at {o['position_m']} by {o['seen_by']} " \
                                 f"{out['seconds_ago']} s ago"
            return out
        for run in reversed(self.past):
            pos = (run.get("final_objects") or {}).get(name)
            if pos:
                return {"ok": True, "object": name, "from_earlier_run": run.get("when"), "last_seen_m": pos,
                        "message": f"not seen in this run. In an earlier run it ended at {pos} "
                                   f"(the table may have changed, look again)"}
        return {"ok": False, "object": name, "message": f"I have no memory of {name}. Use look first."}

    def what_did(self, arm: Optional[str] = None, last_n: int = 6) -> dict:
        acts = [a for a in self.actions if (arm is None or a["arm"] == arm) and a["tool"] not in QUIET_TOOLS]
        return {"ok": True, "actions": [
            f"{a['t']:.0f}s {a['arm']} {a['tool']}{' ' + json.dumps(a['args']) if a['args'] else ''}: "
            f"{'ok' if a['ok'] else 'FAILED' if a['ok'] is False else '-'} {a['message'][:70]}".strip()
            for a in acts[-last_n:]], "message": f"{len(acts)} actions so far"}

    def last_failure(self, arm: Optional[str] = None) -> dict:
        acts = [a for a in self.actions if arm is None or a["arm"] == arm]
        for i in range(len(acts) - 1, -1, -1):
            a = acts[i]
            if a["ok"] is False and a["tool"] not in QUIET_TOOLS:
                fix = next((b for b in acts[i + 1:] if b["tool"] == a["tool"] and b["ok"]), None)
                return {"ok": True, "failed": f"{a['tool']} {json.dumps(a['args'])}", "why": a["message"],
                        "seconds_ago": round(self.now() - a["t"], 1),
                        "fixed_later": bool(fix),
                        "message": f"last failure: {a['tool']} ({a['message'][:80]})"
                                   + ("; it worked on a later try" if fix else "")}
        lessons = [x for r in reversed(self.past) for x in r.get("lessons", [])][:3]
        return {"ok": True, "failed": None, "message": "no failures in this run",
                "lessons_from_earlier_runs": lessons}

    def past_runs(self, last_n: int = 3) -> dict:
        runs = self.past[-last_n:]
        return {"ok": True, "runs": runs, "message": self.past_brief(last_n) or "no earlier runs remembered"}

    def past_brief(self, last_n: int = 3) -> str:
        lines = []
        for r in self.past[-last_n:]:
            res = {True: "success", False: "failed", None: "not checked"}[r.get("success")]
            s = f"{r.get('when', '?')}: {r.get('task', '')[:60]} -> {res}"
            if r.get("lessons"):
                s += ". " + " ".join(r["lessons"][:2])
            lines.append(s)
        return "\n".join(lines)

    def prompt_brief(self) -> str:
        """Short text for the system prompt."""
        text = self.display(self._prompt_brief())
        if self.reasoning is not None:
            text += "\n" + self.reasoning.prompt_brief()
        return text

    def _prompt_brief(self) -> str:
        if not self.past:
            return ("MEMORY: no earlier runs yet. Tools recall, what_did_i_do, last_failure and past_runs "
                    "read the shared memory of this run.")
        return ("MEMORY from earlier runs (newest last):\n" + self.past_brief(3) +
                "\nUse recall, what_did_i_do, last_failure and past_runs to read the shared memory.")

    # ------------------------------------------------------------------ end of run
    def end_run(self, task: str, success: Optional[bool], arms: list[str], scene: str = ""):
        fails = [a for a in self.actions if a["ok"] is False and a["tool"] not in QUIET_TOOLS]
        lessons = []
        for a in fails:
            fixed = any(b["tool"] == a["tool"] and b["ok"] and b["t"] > a["t"] for b in self.actions)
            how = ""
            if fixed:
                between = [b["tool"] for b in self.actions if a["t"] <= b["t"] and b["tool"] in ("diagnose", "look")]
                how = f" Fixed by {' then '.join(dict.fromkeys(between)) or 'trying again'}."
            text = f"{a['arm']} {a['tool']} failed ({a['message'][:60]}).{how}"
            if text not in lessons:
                lessons.append(text)
        self.past.append({
            "when": time.strftime("%Y-%m-%d %H:%M"), "task": task, "arms": arms, "scene": scene,
            "success": success, "steps": len(self.actions), "failures": len(fails), "lessons": lessons[:4],
            "final_objects": {n: o["position_m"] for n, o in self.objects.items() if o.get("position_m")}})
        self.past = self.past[-self.keep_runs:]
        self.save()

    # ------------------------------------------------------------------ video overlay
    def overlay_lines(self, max_lines: int = 4) -> list[str]:
        out = []
        for o in sorted(self.objects.values(), key=lambda o: -o["t"]):
            if "tray" in o["name"]:
                continue
            p = o["position_m"]
            where = f"({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})" if p else "?"
            who = f"held by {o['held_by']}" if o["held_by"] else f"at {where}"
            if self.reasoning is not None:
                b = self.reasoning.belief(o["name"])
                out.append(f"{o['name']}: {who}, {b['confidence']:.2f} sure")
                continue
            out.append(f"{o['name']}: {who}, seen by {o['seen_by'] or '-'} at {o['t']:.0f}s")
        if self.reasoning is not None:
            extra = self.reasoning.overlay_lines()
            out = out[:max(1, max_lines - len(extra))]
            return [self.display(x) for x in out] + extra
        return [self.display(x) for x in out[:max_lines]]

    def _snap(self):
        if self.frame_clock is not None:
            self.timeline.append((self.frame_clock(), self.overlay_lines()))


def add_memory_tools(reg, me: str, memory: Memory, holding_fn: Callable[[], tuple]) -> None:
    """Wrap every tool so it writes to memory, and add the memory tools.
    holding_fn() -> ({arm: held object or None}, {arm: gripper position})."""
    from .agent.tools import _obj

    for name, tool in list(reg.tools.items()):
        fn = tool.fn

        def wrapped(*a, _fn=fn, _name=name, **kw):
            res = _fn(*a, **kw)
            if isinstance(res, dict) and not callable(res.get("_wait")):
                if _name == "look" and res.get("ok"):
                    memory.observe(me, res.get("objects", []), kw.get("camera") or "overhead")
                    seen = {o["name"] for o in res.get("objects", [])}
                    hidden = [{"name": n, "last_seen_m": o["position_m"], "seconds_ago": round(memory.now() - o["t"], 1),
                               "held_by": o["held_by"]}
                              for n, o in memory.objects.items() if n not in seen]
                    if hidden:
                        res["not_seen_now_but_remembered"] = hidden
                if _name == "verify" and res.get("object_pos_m") is not None:
                    memory.observe(me, [{"name": kw.get("object_name") or (a[0] if a else ""),
                                         "position_m": res["object_pos_m"]}], "check camera", "verify")
                if _name == "diagnose" and res.get("position_m") is not None:
                    memory.observe(me, [{"name": kw.get("object_name") or (a[0] if a else ""),
                                         "position_m": res["position_m"]}], "all cameras", "diagnose")
                if _name == "locate_3d" and res.get("ok") and res.get("position_m") is not None:
                    memory.observe(me, [{"name": kw.get("object_name") or (a[0] if a else ""),
                                         "position_m": res["position_m"]}], "all fixed cameras", "locate_3d")
                memory.record(me, _name, kw, res)
                memory.set_holders(*holding_fn())
            return res
        tool.fn = wrapped

    reg.add("recall",
            "Memory: where was this object last seen, by which arm and camera, how long ago, and who holds it. "
            "Works even when no camera can see it right now.",
            _obj({"object_name": {"type": "string"}}, ["object_name"]),
            lambda object_name: memory.where_was(object_name))
    reg.add("what_did_i_do", "Memory: my last actions in this run and their results.",
            _obj({"last_n": {"type": "integer", "description": "how many, default 6"}}),
            lambda last_n=6: memory.what_did(me, int(last_n)))
    reg.add("last_failure",
            "Memory: the last action that failed in this run (any arm), why, and whether a later try worked. "
            "With no failure yet, lessons from earlier runs.",
            _obj({}), lambda: memory.last_failure())
    reg.add("past_runs", "Memory: short summary of earlier runs: task, result and lessons.",
            _obj({"last_n": {"type": "integer"}}), lambda last_n=3: memory.past_runs(int(last_n)))
