"""Reasoning memory: a self-feedback loop for the arms (turn it on with --reasoning).

The normal memory (memory.py) remembers WHAT happened. This layer remembers WHY, and learns from it:

1. Step records. Every tool call is saved as one aligned record: a camera frame, the arm state
   (joints, gripper, what it holds), the reasoning text the planner gave, the action, what the
   agent expected, what really happened, and whether that was a surprise.
2. Beliefs. For every object: where we think it is and how sure we are. The confidence drops as
   time passes, when a camera does not see the object where we thought, and when two views
   disagree. Below 0.6 the advice is "look again before acting".
3. Self-review. At the end of a run the agent reads its own records and outcome and writes
   lessons, each with a confidence. A lesson that helps later goes up, one that does not goes down.
   With a real planner model (--llm nebius) the model also reviews the records and adds lessons.
4. Use. The most useful lessons and the beliefs go into the prompt, and the agents can ask:
   why_did_i, lessons_for, what_do_i_believe.

Lessons and reviews are saved in the same memory file as the runs, so they last across runs.
The step records (with frames) are saved in the run folder, and `yugam export-dataset` turns
them into a LeRobot style dataset with the reasoning as extra fields.
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Callable, Optional

# tools that only talk, wait or read memory: recorded, but no expectation
TALK_TOOLS = {"send_message", "wait_for_message", "team_status", "get_robot_info", "recall", "what_did_i_do",
              "last_failure", "past_runs", "why_did_i", "lessons_for", "what_do_i_believe", "finish"}
GRASP_TOOLS = {"pick", "receive"}
HALF_LIFE_S = 30.0           # sim seconds for a belief to lose half its confidence
LOOK_AGAIN_BELOW = 0.6


def _ok(r):
    return bool(r.get("ok"))


EXPECT: dict[str, tuple[str, Callable[[dict], bool]]] = {
    "pick": ("I will hold {object_name}", lambda r: bool(r.get("ok") and r.get("holding"))),
    "receive": ("I will hold {object_name}", lambda r: bool(r.get("ok") and r.get("holding"))),
    "present": ("I hold it still at the handover point", _ok),
    "place": ("{target} gets the object I hold", _ok),
    "verify": ("the camera shows {object_name} on {target}", lambda r: bool(r.get("success"))),
    "check_partner_grip": ("the cameras see {object_name} in {partner}'s fingers",
                           lambda r: bool(r.get("in_gripper"))),
    "release_and_retreat": ("I let go and move back", _ok),
    "look": ("I see the objects on the table", _ok),
    "locate": ("I find {description}", _ok),
    "locate_3d": ("the cameras find {object_name}", _ok),
    "diagnose": ("the cameras find where {object_name} is", _ok),
    "move_to": ("the arm reaches the point", _ok),
    "go_home": ("the arm goes home", _ok),
}


def _fmt(template: str, args: dict) -> str:
    class D(dict):
        def __missing__(self, k):
            return "it" if k != "partner" else "the partner"
    return template.format_map(D({k: v for k, v in (args or {}).items()}))


def _obj_of(args: dict) -> Optional[str]:
    for k in ("object_name", "object", "target", "name"):
        v = (args or {}).get(k)
        if isinstance(v, str) and v:
            return v
    return None


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+(?:_[a-z]+)*", (text or "").lower()))


class ReasoningMemory:
    def __init__(self, memory, path: Optional[str] = None, keep_lessons: int = 30):
        self.memory = memory                 # the normal Memory (objects, actions, clock, display)
        self.path = Path(path) if path else (memory.path if memory is not None else None)
        self.keep_lessons = keep_lessons
        self.steps: list[dict] = []
        self.conflicts: list[dict] = []      # cameras disagree with the belief
        self.missed: dict[str, float] = {}   # object -> time a look did not see it
        self.lessons: list[dict] = []
        self.reviews: list[dict] = []
        self.used_lessons: dict[str, set] = {}   # lesson id -> arms that read it this run
        self.frame_fn: Optional[Callable[[str], Optional[object]]] = None   # arm -> rgb image
        self.state_fn: Optional[Callable[[str], dict]] = None               # arm -> arm state
        self.out_dir: Optional[Path] = None   # run folder for steps.jsonl and frames
        self._n_frames = 0
        self._load()

    # ------------------------------------------------------------------ file
    def _load(self):
        if not self.path or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text())
            self.lessons = list(data.get("lessons", []))
            self.reviews = list(data.get("reviews", []))[-10:]
        except Exception:  # noqa: BLE001  a broken file never stops a run
            pass

    def extra(self) -> dict:
        """What Memory.save writes next to the runs."""
        return {"lessons": self.lessons[-self.keep_lessons:], "reviews": self.reviews[-10:]}

    def now(self) -> float:
        return self.memory.now() if self.memory is not None else round(time.monotonic(), 2)

    def show(self, x):
        return self.memory.display(x) if self.memory is not None else x

    # ------------------------------------------------------------------ 1. step records
    def before(self, arm: str, tool: str) -> Optional[dict]:
        """What the arm sees and feels just before an action: the observation of the step record."""
        if tool in TALK_TOOLS:
            return None
        pre = {"state": None, "frame": None}
        if self.state_fn:
            try:
                pre["state"] = self.state_fn(arm)
            except Exception:  # noqa: BLE001
                pass
        if self.out_dir is not None and self.frame_fn is not None:
            self._n_frames += 1
            pre["frame"] = self._save_frame(arm, self._n_frames)
        return pre

    def record_step(self, arm: str, tool: str, args: dict, result: dict, why: str = "",
                    pre: Optional[dict] = None) -> dict:
        exp = EXPECT.get(tool)
        expect = _fmt(exp[0], args) if exp else None
        actual_ok = exp[1](result) if exp else None
        msg = str(result.get("message") or result.get("where") or "")[:200] if isinstance(result, dict) else ""
        obj = _obj_of(args)
        step = {"i": len(self.steps), "t": self.now(), "arm": arm, "tool": tool,
                "args": {k: v for k, v in (args or {}).items() if k != "data"},
                "why": (why or "").strip()[:400], "belief": self._belief_line(obj) if obj else None,
                "expect": expect, "actual": msg,
                "ok": result.get("success", result.get("ok")) if isinstance(result, dict) else None,
                "matched": actual_ok, "surprise": bool(exp) and not actual_ok,
                "state_before": (pre or {}).get("state"), "frame": (pre or {}).get("frame"), "state": None}
        if self.state_fn and tool not in TALK_TOOLS:
            try:
                step["state"] = self.state_fn(arm)
            except Exception:  # noqa: BLE001
                pass
        self.steps.append(step)
        if self.out_dir is not None:
            with open(self.out_dir / "steps.jsonl", "a") as f:
                f.write(json.dumps(self.show(step), default=str) + "\n")   # in the names the agents see
        return step

    def _save_frame(self, arm: str, i: int) -> Optional[str]:
        try:
            from PIL import Image
            rgb = self.frame_fn(arm)
            if rgb is None:
                return None
            (self.out_dir / "frames").mkdir(parents=True, exist_ok=True)
            name = f"frames/{i:04d}_{arm}.jpg"
            Image.fromarray(rgb).save(self.out_dir / name, quality=85)
            return name
        except Exception:  # noqa: BLE001
            return None

    def why_did_i(self, arm: Optional[str], tool: Optional[str] = None, object_name: Optional[str] = None,
                  last_n: int = 3) -> dict:
        hits = [s for s in self.steps if (arm is None or s["arm"] == arm) and s["tool"] not in TALK_TOOLS
                and (not tool or s["tool"] == tool) and (not object_name or object_name in json.dumps(s["args"]))]
        out = []
        for s in hits[-last_n:]:
            res = "as expected" if s["matched"] else "SURPRISE" if s["surprise"] else "-"
            out.append(f"{s['t']:.0f}s {s['arm']} {s['tool']}: why '{s['why'][:90]}'; expected "
                       f"'{s['expect']}'; got '{s['actual'][:70]}' ({res})")
        return {"ok": True, "steps": out,
                "message": f"{len(hits)} matching steps" if hits else "no matching steps in this run"}

    # ------------------------------------------------------------------ 2. beliefs
    def observed(self, name: str, new_pos, by: str):
        """Called before Memory stores a new sighting: did the cameras move the object behind our back?"""
        o = self.memory.objects.get(name) if self.memory is not None else None
        self.missed.pop(name, None)
        if not o or o.get("held_by") or o.get("position_m") is None or new_pos is None:
            return
        moved_by_us = any(a["t"] >= o["t"] and name in json.dumps(a["args"])
                          and a["tool"] not in ("look", "recall", "verify", "diagnose", "locate_3d")
                          for a in self.memory.actions)
        d = math.dist(o["position_m"][:2], list(new_pos)[:2])
        if d > 0.03 and not moved_by_us:
            self.conflicts.append({"t": self.now(), "object": name, "was": o["position_m"],
                                   "now": [round(float(x), 3) for x in new_pos], "by": by,
                                   "distance_m": round(d, 3)})

    def not_seen(self, names: list[str]):
        t = self.now()
        for n in names:
            o = self.memory.objects.get(n) if self.memory is not None else None
            if o and not o.get("held_by"):
                self.missed[n] = t

    def belief(self, name: str) -> dict:
        o = self.memory.objects.get(name) if self.memory is not None else None
        if not o:
            for run in reversed(self.memory.past if self.memory is not None else []):
                pos = (run.get("final_objects") or {}).get(name)
                if pos:
                    return {"object": name, "position_m": pos, "confidence": 0.3, "source": "an earlier run",
                            "advice": "only known from an earlier run: look again before acting"}
            return {"object": name, "position_m": None, "confidence": 0.0, "source": None,
                    "advice": "no belief yet: look first"}
        if o.get("held_by"):
            return {"object": name, "position_m": o["position_m"], "confidence": 0.97,
                    "source": f"held by {o['held_by']}", "advice": f"held by {o['held_by']}"}
        age = max(self.now() - o["t"], 0.0)
        conf = float(o.get("confidence", 0.9)) * 0.5 ** (age / HALF_LIFE_S)
        why = [f"seen {age:.0f}s ago by {o.get('seen_by')}"]
        recent = [c for c in self.conflicts if c["object"] == name and self.now() - c["t"] < 20]
        if recent:
            conf = min(conf, 0.5)
            why.append(f"cameras disagree by {recent[-1]['distance_m'] * 100:.0f} cm")
        if name in self.missed:
            conf *= 0.5
            why.append("a later look did not see it there")
        conf = round(conf, 2)
        advice = "ok to act" if conf >= LOOK_AGAIN_BELOW else "not sure: look again before acting"
        return {"object": name, "position_m": o["position_m"], "confidence": conf,
                "source": ", ".join(why), "advice": advice}

    def _belief_line(self, name: str) -> str:
        b = self.belief(name)
        return f"{name}: {b['confidence']:.2f} sure ({b['advice']})"

    def what_do_i_believe(self, object_name: Optional[str] = None) -> dict:
        if object_name:
            b = self.belief(object_name)
            return {"ok": True, **b, "message": f"{object_name}: {b['confidence']:.2f} sure, {b['advice']}"}
        names = [n for n in (self.memory.objects if self.memory is not None else {}) if "tray" not in n
                 and n not in ("fixture", "reject_tray")]
        bel = [self.belief(n) for n in names]
        return {"ok": True, "beliefs": bel,
                "message": "; ".join(f"{b['object']} {b['confidence']:.2f}" for b in bel) or "no beliefs yet"}

    # ------------------------------------------------------------------ 3. lessons
    def lessons_for(self, topic: str = "", arm: Optional[str] = None, k: int = 3) -> dict:
        found = self.relevant(topic, k)
        for les in found:
            self.used_lessons.setdefault(les["id"], set()).add(arm or "?")
        return {"ok": True, "lessons": [self._lesson_view(x) for x in found],
                "message": (f"{len(found)} lessons: " + " | ".join(x["text"] for x in found)) if found
                else "no lessons about this yet"}

    def relevant(self, topic: str, k: int = 3) -> list[dict]:
        w = _words(topic)
        scored = []
        for les in self.lessons:
            if les.get("confidence", 0) < 0.15:
                continue
            overlap = len(w & _words(les["key"] + " " + les["text"])) if w else 1
            if overlap:
                scored.append((overlap * les["confidence"], les))
        scored.sort(key=lambda x: -x[0])
        return [s[1] for s in scored[:k]]

    @staticmethod
    def _lesson_view(les: dict) -> dict:
        return {"text": les["text"], "confidence": round(les["confidence"], 2), "advice": les.get("advice", {}),
                "worked": les.get("worked", 0), "failed": les.get("failed", 0), "from": les.get("source", "rules")}

    def _lesson(self, key: str, text: str, advice: Optional[dict] = None, conf: float = 0.5,
                evidence: str = "", source: str = "self-review", short: str = "") -> dict:
        for les in self.lessons:
            if les["key"] == key:
                les["seen"] = les.get("seen", 1) + 1
                les["evidence"] = (les.get("evidence", []) + [evidence])[-5:]
                les["updated"] = time.strftime("%Y-%m-%d %H:%M")
                return les
        les = {"id": f"L{len(self.lessons) + 1}-{int(time.time()) % 100000}", "key": key, "text": text,
               "short": short or text[:55], "advice": advice or {}, "confidence": conf, "worked": 0, "failed": 0, "seen": 1,
               "evidence": [evidence], "source": source, "created": time.strftime("%Y-%m-%d %H:%M"),
               "updated": time.strftime("%Y-%m-%d %H:%M")}
        self.lessons.append(les)
        return les

    @staticmethod
    def _adjust(les: dict, worked: bool):
        if worked:
            les["worked"] = les.get("worked", 0) + 1
            les["confidence"] = round(min(0.95, les["confidence"] + 0.2 * (1 - les["confidence"]) + 0.05), 2)
        else:
            les["failed"] = les.get("failed", 0) + 1
            les["confidence"] = round(max(0.05, les["confidence"] - 0.25), 2)

    def review(self, task: str, success: Optional[bool], llm=None) -> dict:
        """Self-review: read this run's step records and outcome, and learn from them."""
        new, confirmed, weakened = [], [], []
        steps = [s for s in self.steps if s["tool"] not in TALK_TOOLS]

        def slipped_text(s):
            return s["surprise"] and any(w in s["actual"] for w in
                                         ("empty after lifting", "closed on nothing", "nothing in the gripper",
                                          "dropped"))

        for i, s in enumerate(steps):
            obj = _obj_of(s["args"]) or "the object"
            if s["tool"] in GRASP_TOOLS and s["ok"]:
                # did it slip later, before this arm grasped again?
                later = []
                for x in steps[i + 1:]:
                    if x["arm"] == s["arm"] and x["tool"] in GRASP_TOOLS:
                        break
                    if x["arm"] == s["arm"]:
                        later.append(x)
                bad = next((x for x in later if x["tool"] in ("present", "place", "move_to") and slipped_text(x)),
                           None)
                self._grasp_outcome(s, obj, bad, steps[i + 1:], new, confirmed, weakened)
            elif s["tool"] in GRASP_TOOLS:
                self._grasp_outcome(s, obj, s if slipped_text(s) else None, steps[i + 1:], new, confirmed, weakened)
            elif s["surprise"] and s["tool"] == "check_partner_grip":
                les = self._lesson(f"handover {obj}",
                                   f"A partner said it held {obj}, but the cameras did not see it. "
                                   f"Never let go before the cameras confirm.", {}, 0.6, s["actual"][:80])
                new.append(les["text"])
            elif s["surprise"] and s["tool"] == "verify":
                tgt = s["args"].get("target", "the target")
                les = self._lesson(f"place {obj} {tgt}",
                                   f"{obj} was not on {tgt} after the place ({s['actual'][:60]}). "
                                   f"Check with verify and diagnose after every place.", {}, 0.5, s["actual"][:80])
                new.append(les["text"])
        expected = [s for s in steps if s["expect"]]
        right = sum(1 for s in expected if s["matched"])
        acc = round(right / len(expected), 2) if expected else None
        llm_lessons = self._llm_review(llm, task, success) if llm is not None else []
        new += llm_lessons
        surprises = [f"{s['arm']} {s['tool']}: expected '{s['expect']}', got '{s['actual'][:60]}'"
                     for s in steps if s["surprise"]]
        summary = (f"{'Success' if success else 'Failed' if success is False else 'Not checked'}. "
                   f"{len(steps)} actions, {len(surprises)} surprise{'' if len(surprises) == 1 else 's'}, my expectations were right "
                   f"{right} of {len(expected)} times.")
        rev = {"when": time.strftime("%Y-%m-%d %H:%M"), "task": task, "success": success, "summary": summary,
               "expectation_accuracy": acc, "surprises": surprises[:5], "new_lessons": new[:5],
               "confirmed": confirmed[:5], "weakened": weakened[:5],
               "lessons_used": sorted(self.used_lessons)}
        self.reviews.append(rev)
        self.reviews = self.reviews[-10:]
        self.lessons = sorted(self.lessons, key=lambda x: -x["confidence"])[:self.keep_lessons]
        if self.out_dir is not None:
            (self.out_dir / "review.json").write_text(json.dumps(self.show(rev), indent=1, default=str))
        return rev

    def _grasp_outcome(self, s, obj, bad, rest, new, confirmed, weakened):
        """One grasp: learn from a slip, or score the lesson that was followed."""
        grip = s["args"].get("grip", "normal")
        key = f"grasp {obj}"
        les = next((x for x in self.lessons if x["key"] == key), None)
        if les and grip != "normal" and les.get("advice", {}).get("grip") == grip:
            self._adjust(les, worked=bad is None)
            lst = confirmed if bad is None else weakened
            if les["text"] not in lst:
                lst.append(les["text"])
            return
        if bad is None:
            return
        les = self._lesson(key, f"{obj} slipped out of the gripper after a {grip} grasp. "
                                f"Grasp {obj} with grip=firm next time.",
                           {"grip": "firm"}, 0.5, f"{s['arm']} {bad['tool']} at {bad['t']:.0f}s: {bad['actual'][:80]}",
                           short=f"grasp {obj} with a firm grip (it slipped)")
        new.append(les["text"])

    def _llm_review(self, llm, task: str, success) -> list[str]:
        """Ask the planner model to review the records too (only with a real model)."""
        lines = [f"{s['arm']} {s['tool']} {json.dumps(s['args'])[:60]} | why: {s['why'][:80]} | expected: "
                 f"{s['expect']} | got: {s['actual'][:80]} | {'SURPRISE' if s['surprise'] else 'ok'}"
                 for s in self.steps if s["tool"] not in TALK_TOOLS][-40:]
        prompt = ("You are a robot arm reviewing your own work. Task: " + task + f". Result: {success}.\n"
                  "Your steps (action | your reason | what you expected | what happened):\n" + "\n".join(lines) +
                  "\nWrite at most 3 short lessons that would help next time. Reply JSON only: "
                  '{"lessons": [{"key": "short topic with the object name", "text": "one sentence"}]}')
        try:
            from .llm.client import extract_json
            turn = llm.chat([{"role": "user", "content": prompt}])
            data = extract_json(turn.content) or {}
        except Exception:  # noqa: BLE001  the review must never break a run
            return []
        out = []
        for item in (data.get("lessons") or [])[:3]:
            if isinstance(item, dict) and item.get("text"):
                les = self._lesson(str(item.get("key") or item["text"][:40]).lower(), str(item["text"])[:200], {},
                                   0.4, "model self-review", source="model")
                out.append(les["text"])
        return out

    # ------------------------------------------------------------------ 4. prompt and video
    def prompt_brief(self) -> str:
        top = sorted(self.lessons, key=lambda x: -x["confidence"])[:3]
        lines = ["REASONING MEMORY: before you act, say why, and what you expect to happen. "
                 "Tools: lessons_for (what earlier runs taught), what_do_i_believe (how sure you are where "
                 "things are; look again below 0.6), why_did_i (your own earlier reasons)."]
        if top:
            lines.append("Lessons from self-review of earlier runs (confidence 0..1):")
            lines += [f"- ({x['confidence']:.2f}) {x['text']}" for x in top]
        if self.reviews:
            lines.append("Last review: " + self.reviews[-1]["summary"])
        return self.show("\n".join(lines))

    def overlay_lines(self) -> list[str]:
        out = []
        used = [x for x in self.lessons if x["id"] in self.used_lessons]
        if used:
            x = used[-1]
            out.append(f"lesson ({x['confidence']:.2f}): {x.get('short') or x['text']}")
        return [self.show(x) for x in out]


def add_reasoning_tools(reg, me: str, rm: ReasoningMemory) -> None:
    """Wrap every tool so each call is saved as a step record, and add the reasoning tools.
    The agent loop puts the planner's text for the current turn in reg.thought."""
    from .agent.tools import _obj

    for name, tool in list(reg.tools.items()):
        fn = tool.fn

        def wrapped(*a, _fn=fn, _name=name, **kw):
            why = getattr(reg, "thought", "")
            pre = rm.before(me, _name)
            res = _fn(*a, **kw)
            if isinstance(res, dict) and callable(res.get("_wait")):
                poll = res["_wait"]

                def wait_and_record(_poll=poll):
                    got = _poll()
                    if got is not None:
                        rm.record_step(me, _name, kw, got, why, pre)
                    return got
                res["_wait"] = wait_and_record
                return res
            if isinstance(res, dict):
                if _name == "look" and res.get("ok"):
                    seen = {o.get("name") for o in res.get("objects", [])}
                    rm.not_seen([n for n in (rm.memory.objects if rm.memory else {}) if n not in seen])
                rm.record_step(me, _name, kw, res, why, pre)
            return res
        tool.fn = wrapped

    reg.add("lessons_for",
            "Reasoning memory: lessons that self-review of earlier runs wrote about an object and an action "
            "(grasp, place, handover), each with a confidence and advice such as grip=firm. Read them before acting.",
            _obj({"object_name": {"type": "string"},
                  "action": {"type": "string", "description": "grasp, place or handover (optional)"}}),
            lambda object_name="", action="": rm.lessons_for(f"{action or ''} {object_name or ''}".strip(), me))
    reg.add("what_do_i_believe",
            "Reasoning memory: where I think an object is and how sure I am (0..1). The confidence drops with "
            "time, when a look does not see it, and when cameras disagree. Below 0.6: look again before acting.",
            _obj({"object_name": {"type": "string"}}),
            lambda object_name=None: rm.what_do_i_believe(object_name))
    reg.add("why_did_i",
            "Reasoning memory: my earlier steps in this run with the reason I gave, what I expected and what "
            "really happened. Filter by tool or object.",
            _obj({"tool": {"type": "string"}, "object_name": {"type": "string"},
                  "last_n": {"type": "integer"}}),
            lambda tool=None, object_name=None, last_n=3: rm.why_did_i(me, tool, object_name, int(last_n)))
