"""MockPlanner: a rule based stand in for the LLM.

It speaks the same interface as NebiusClient (chat -> tool calls), reads
the tool results, and reacts to failure (retry, re-look). Use it to run the
whole harness offline, in tests, and as a baseline to compare real models.

Understands tasks like:
  "put the red cube on the blue tray"
  "put the red cube in the blue tray and the green cube in the purple tray"
  "stack the yellow cube on the green cube"
  "sort all cubes onto the purple tray"
  "move the tool to 0.3 0.1 0.2"
  "wave"
"""
from __future__ import annotations

import json
import re
from typing import Optional

from .client import AssistantTurn, LLMClient, ToolCall

COLORS = ("red", "green", "yellow", "blue", "purple", "orange")


def parse_task(task: str) -> list[tuple]:
    t = task.lower()
    m = re.search(r"move (?:the )?(?:tool|arm|gripper) to\s*\(?\s*([-\d.]+)[ ,]+([-\d.]+)[ ,]+([-\d.]+)", t)
    if m:
        return [("move", [float(m.group(i)) for i in (1, 2, 3)])]
    if "wave" in t:
        return [("policy", "wave")]
    jobs = []
    m = re.search(r"(?:all|every) (?:the )?cubes? (?:on|in|into|onto|to) (?:the )?(\w+) (tray|cube)", t)
    if m:
        return [("all", f"{m.group(1)}_{m.group(2)}")]
    for m in re.finditer(r"(\w+) (cube|block|part)\s+(?:on|in|into|onto|to|on top of)\s+(?:the )?(\w+) "
                         r"(tray|cube|block|bin|part)", t):
        c1, c2 = m.group(1), m.group(3)
        if c1 in COLORS and c2 in COLORS:
            obj = f"{c1}_{'part' if m.group(2) == 'part' else 'cube'}"
            kind = {"tray": "tray", "bin": "bin", "part": "part"}.get(m.group(4), "cube")
            jobs.append(("pickplace", obj, f"{c2}_{kind}"))
    if jobs and re.search(r"\bpark\b", t):
        jobs.append(("park",))
    if not jobs:
        # "the cube closest to the blue tray": a description, found by a point sub-goal (vision + depth)
        d = re.search(r"(the (?:\w+ )?(?:cube|block|object) (?:closest|nearest|farthest|furthest) "
                      r"(?:to|from) (?:the )?\w+ (?:tray|cube))", t)
        tgt = re.search(r"(?:on|in|into|onto) (?:the )?(\w+) tray\W*$", t)
        if d and tgt and tgt.group(1) in COLORS:
            jobs.append(("pickplace", d.group(1), f"{tgt.group(1)}_tray"))
    return jobs


class MockPlanner(LLMClient):
    name = "mock"

    def __init__(self, max_retries: int = 2):
        self.max_retries = max_retries
        self.queue: Optional[list[tuple[str, dict]]] = None
        self.jobs: list = []
        self.job_i = 0
        self.retries = 0
        self.phase = "start"
        self.results: list[bool] = []
        self.visible: list[str] = []
        self.native_tools = True

    def _call(self, name, content="", **args) -> AssistantTurn:
        return AssistantTurn(content=content, tool_calls=[ToolCall(name, args)])

    def chat(self, messages, tools=None) -> AssistantTurn:
        task = next((m["content"] for m in messages if m["role"] == "user"), "")
        last = messages[-1]
        res = {}
        if last["role"] == "tool":
            try:
                res = json.loads(last["content"])
            except Exception:
                res = {}
        if self.phase == "start":
            self.jobs = parse_task(task)
            self.phase = "info"
            return self._call("get_robot_info", "I will check the robot first.")
        if self.phase == "info":
            self.phase = "look"
            return self._call("look", "Now I look at the table.")
        if self.phase == "look":
            self.visible = [o["name"] for o in res.get("objects", [])]
            if not self.jobs:
                self.phase = "done"
                return self._call("finish", "I did not understand the task.", success=False,
                                  summary=f"Could not parse task: {task!r}")
            if self.jobs[0][0] == "all":
                tgt = self.jobs[0][1]
                self.jobs = [("pickplace", n, tgt) for n in self.visible if n.endswith("cube") and n != tgt]
            self.phase = "next_job"
        if self.phase == "next_job":
            if self.job_i >= len(self.jobs):
                self.phase = "done"
                ok = all(self.results) and bool(self.results)
                return self._call("finish", "All steps checked.", success=ok,
                                  summary=f"{sum(self.results)}/{len(self.results)} steps verified")
            job = self.jobs[self.job_i]
            if job[0] == "move":
                self.phase = "after_move"
                x, y, z = job[1]
                return self._call("move_to", f"Moving the tool to {job[1]}.", x=x, y=y, z=z)
            if job[0] == "park":
                self.phase = "after_move"
                return self._call("go_home", "All parts are sorted. Parking the arm in its safe pose.")
            if job[0] == "policy":
                self.phase = "after_policy"
                return self._call("run_policy", "Running the wave policy.", name=job[1], seconds=4)
            self.phase = "after_pick"
            return self._call("pick", f"Picking {job[1]}.", object_name=job[1])
        if self.phase == "after_move" or self.phase == "after_policy":
            self.results.append(bool(res.get("ok")))
            self.job_i += 1
            self.phase = "next_job"
            if not res.get("ok"):
                self.phase = "done"
                return self._call("finish", "The move was refused.", success=False,
                                  summary=f"Move refused: {'; '.join(res.get('reasons', [])) or res.get('message')}")
            return self.chat(messages, tools)
        job = self.jobs[self.job_i] if self.job_i < len(self.jobs) else None
        if self.phase == "after_pick":
            if res.get("ok"):
                if res.get("holding") and res["holding"] != job[1]:   # a description: from now on use the name
                    job = self.jobs[self.job_i] = (job[0], res["holding"], *job[2:])
                self.phase = "after_place"
                return self._call("place", f"Placing on {job[2]}.", target=job[2])
            return self._retry_or_skip(f"pick of {job[1]} failed: {res.get('message')}")
        if self.phase == "after_place":
            self.phase = "after_verify"
            return self._call("verify", "Checking with the camera.", object_name=job[1], target=job[2])
        if self.phase == "after_verify":
            if res.get("success"):
                self.results.append(True)
                self.job_i += 1
                self.retries = 0
                self.phase = "next_job"
                return self.chat(messages, tools)
            return self._retry_or_skip(f"verify said no: {res.get('message')}")
        if self.phase == "after_diagnose" and "my gripper" in str(res.get("message", "")) and job is not None:
            self.phase = "after_place"   # the part is still in the hand: go and place it
            return self._call("place", f"Diagnosis: {res.get('message')}. Placing it on {job[2]}.", target=job[2])
        if self.phase == "after_diagnose":
            self.phase = "relook"
            return self._call("look", f"Diagnosis: {res.get('where')}. {res.get('advice', '')}".strip())
        if self.phase == "relook":
            self.phase = "after_pick"
            return self._call("pick", "Trying the pick again.", object_name=job[1])
        return self._call("finish", "Stopping.", success=False, summary="planner reached an unknown state")

    def _retry_or_skip(self, why: str) -> AssistantTurn:
        if self.retries < self.max_retries:
            self.retries += 1
            self.phase = "after_diagnose"
            job = self.jobs[self.job_i]
            return self._call("diagnose", f"{why}. Finding out what happened before retry {self.retries}.",
                              object_name=job[1])
        self.results.append(False)
        self.job_i += 1
        self.retries = 0
        self.phase = "next_job"
        return AssistantTurn(content=f"{why}. Giving up on this step.", tool_calls=[ToolCall("look", {})])
