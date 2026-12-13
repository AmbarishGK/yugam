"""The agent loop: think -> call a tool -> read the result -> repeat.

    task text
       |
    planner LLM (Nebius or mock)  <---------------------+
       |  tool call                                      |
    ToolRegistry -> Skills -> Robot -> SafetyGuard -> backend (sim / real)
       |  JSON result (+ camera images saved to runs/)   |
       +-------------------------------------------------+

Stops when the planner calls finish, or after max_steps. The final
"success" reported by the harness comes from the verify results, not
from the model.

The loop can run on its own (Agent.run) or one step at a time
(Agent.start + Agent.step), which is how the Team runner lets several
arms take turns. A tool can return {"_wait": poll_fn}: the agent then
pauses (step returns "waiting") until poll_fn() returns a result, for
example a message from another arm.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from ..llm.client import LLMClient
from ..runlog import RunLog
from .prompts import SYSTEM_PROMPT, TEXT_TOOL_FORMAT
from .tools import ToolRegistry, short


@dataclass
class AgentResult:
    task: str
    finished: bool
    claimed_success: Optional[bool]
    verified_success: Optional[bool]
    summary: str
    steps: int
    tool_calls: dict = field(default_factory=dict)
    safety_blocks: int = 0
    llm_tokens: dict = field(default_factory=dict)
    wall_time_s: float = 0.0
    run_dir: Optional[str] = None
    name: str = ""

    def to_dict(self):
        return self.__dict__.copy()


class Agent:
    def __init__(self, llm: LLMClient, tools: ToolRegistry, robot, log: Optional[RunLog] = None,
                 max_steps: int = 40, name: str = "", extra_prompt: str = ""):
        self.llm = llm
        self.tools = tools
        self.robot = robot
        self.log = log or RunLog(enabled=False)
        self.max_steps = max_steps
        self.name = name or robot.spec.name
        self.extra_prompt = extra_prompt
        self._pending: Optional[tuple[str, str, Callable[[], Optional[dict]]]] = None
        self.status = "idle"

    # ------------------------------------------------------------------ prompt
    def system_prompt(self) -> str:
        s = self.robot.spec
        ws = self.robot.guard.cfg.workspace
        p = SYSTEM_PROMPT.format(
            arm_name=s.name, dof=s.dof, joint_names=", ".join(s.joint_names),
            gripper="with a parallel gripper" if s.gripper else "no gripper",
            ws_x=f"{ws.lo[0]}..{ws.hi[0]}", ws_y=f"{ws.lo[1]}..{ws.hi[1]}", ws_z=f"{ws.lo[2]}..{ws.hi[2]}")
        if self.extra_prompt:
            p += "\n" + self.extra_prompt
        if not getattr(self.llm, "native_tools", True):
            p += TEXT_TOOL_FORMAT + "\n".join(
                f"- {t.name}: {t.description} args schema: {json.dumps(t.parameters['properties'])}"
                for t in self.tools.tools.values())
        return p

    def _say(self, text: str):
        self.log.say(f"[{self.name}] {text}" if self.name and self.extra_prompt else text)

    # ------------------------------------------------------------------ stepping
    def start(self, task: str) -> None:
        self.task = task
        self.t0 = time.time()
        self.msgs: list[dict] = [{"role": "system", "content": self.system_prompt()},
                                 {"role": "user", "content": task}]
        self.counts: dict[str, int] = {}
        self.verifies: dict[str, bool] = {}
        self.tokens = {"prompt_tokens": 0, "completion_tokens": 0}
        self.steps = 0
        self.nudged = False
        self.status = "running"
        self.tools.finished = None
        self.log.event("task", agent=self.name, task=task, llm=getattr(self.llm, "name", "?"),
                       arm=self.robot.spec.summary())
        self._say(f"[task] {task}   (planner: {getattr(self.llm, 'name', '?')}, arm: "
                  f"{self.robot.spec.name}, {self.robot.dof} joints)")

    def _tool_result(self, call_id: str, name: str, result: dict):
        if getattr(self.llm, "native_tools", True):
            self.msgs.append({"role": "tool", "tool_call_id": call_id, "content": short(result)})
        else:
            self.msgs.append({"role": "user", "content": f"Result of {name}: {short(result)}"})

    def step(self) -> str:
        """Do one planner turn. Returns 'running', 'waiting' or 'done'."""
        if self.status == "done":
            return "done"
        if self._pending is not None:
            call_id, name, poll = self._pending
            got = poll()
            if got is None:
                self.status = "waiting"
                return "waiting"
            self._pending = None
            self.log.event("tool", agent=self.name, name=name, result=got, resumed=True)
            self._say(f"   -> {_brief(got)}")
            self._tool_result(call_id, name, got)
            self.status = "running"
        if self.steps >= self.max_steps:
            return self._end()
        self.steps += 1
        native_before = getattr(self.llm, "native_tools", True)
        turn = self.llm.chat(self.msgs, self.tools.schemas())
        if native_before and not getattr(self.llm, "native_tools", True):
            self.msgs[0]["content"] = self.system_prompt()  # switched to text tool format
        for k, v in (turn.usage or {}).items():
            self.tokens[k] = self.tokens.get(k, 0) + (v or 0)
        if turn.content:
            self._say(f"[think] {turn.content.strip()[:300]}")
        self.log.event("llm", agent=self.name, content=turn.content,
                       tool_calls=[c.__dict__ for c in turn.tool_calls], usage=turn.usage)
        if not turn.tool_calls:
            if self.nudged:
                return self._end()
            self.nudged = True
            self.msgs.append({"role": "assistant", "content": turn.content or ""})
            self.msgs.append({"role": "user", "content": "Please continue by calling a tool, or call finish."})
            return "running"
        native = getattr(self.llm, "native_tools", True)
        calls = turn.tool_calls if native else turn.tool_calls[:1]
        self.msgs.append(turn.to_message() if native else {
            "role": "assistant", "content": turn.content or json.dumps({"tool": calls[0].name, "args": calls[0].args})})
        self.tools.thought = turn.content or ""   # the reasoning memory saves this as the 'why'
        waiting = None
        for call in calls:
            if waiting is not None:   # a wait came first: later calls in the same turn are not run
                self._tool_result(call.id, call.name, {"ok": False, "message": "not run: an earlier wait is pending"})
                continue
            self.counts[call.name] = self.counts.get(call.name, 0) + 1
            self._say(f"[tool] {call.name}({json.dumps(call.args)[:160]})")
            result = self.tools.call(call.name, call.args)
            if isinstance(result, dict) and callable(result.get("_wait")):
                waiting = (call.id, call.name, result["_wait"])
                self.log.event("tool", agent=self.name, name=call.name, args=call.args, result="(waiting)")
                continue
            self.log.event("tool", agent=self.name, name=call.name, args=call.args, result=result)
            self._say(f"   -> {_brief(result)}")
            if call.name == "verify" and "success" in result:
                self.verifies[f"{call.args.get('object_name')}->{call.args.get('target')}"] = bool(result["success"])
            self._tool_result(call.id, call.name, result)
        if waiting is not None:
            self._pending = waiting
            self.status = "waiting"
            return "waiting"
        if self.tools.finished is not None:
            return self._end()
        return "running"

    def give_up_wait(self, why: str = "timed out: no message came") -> None:
        """Answer a pending wait with a timeout, so the agent can go on."""
        if self._pending is not None:
            call_id, name, _ = self._pending
            self._pending = None
            res = {"ok": False, "message": why}
            self.log.event("tool", agent=self.name, name=name, result=res, resumed=True)
            self._say(f"   -> {_brief(res)}")
            self._tool_result(call_id, name, res)
            self.status = "running"

    def _end(self) -> str:
        self.status = "done"
        return "done"

    def result(self) -> AgentResult:
        fin = self.tools.finished
        verified = all(self.verifies.values()) if self.verifies else None
        if verified and fin is not None and fin.get("success") is False:
            verified = False   # a step was skipped: it was never checked, so it is not a success
        res = AgentResult(task=self.task, finished=fin is not None,
                          claimed_success=None if fin is None else fin["success"],
                          verified_success=verified, summary=(fin or {}).get("summary", "did not finish"),
                          steps=self.steps, tool_calls=self.counts, safety_blocks=self.robot.guard.blocked_count,
                          llm_tokens=self.tokens, wall_time_s=round(time.time() - self.t0, 2),
                          run_dir=str(self.log.dir), name=self.name)
        self.log.event("result", **res.to_dict())
        flag = ("" if res.claimed_success == verified or verified is None
                else "  (model claim and camera check disagree!)")
        self._say(f"[done] claimed={res.claimed_success} verified={verified} steps={self.steps} "
                  f"blocks={res.safety_blocks}{flag}\n       {res.summary}")
        return res

    def run(self, task: str) -> AgentResult:
        self.start(task)
        while True:
            st = self.step()
            if st == "done":
                break
            if st == "waiting":   # alone, nobody will answer
                self.give_up_wait("nobody else is running, so no message will come")
        return self.result()


def _brief(r: dict) -> str:
    if not isinstance(r, dict):
        return str(r)[:200]
    keep = {k: r[k] for k in ("ok", "success", "message", "holding", "reasons", "name", "position_m",
                              "from", "text") if k in r}
    if "objects" in r:
        keep["objects"] = [f"{o['name']}@{o['position_m']}" for o in r["objects"]]
    return json.dumps(keep, default=str)[:300]
