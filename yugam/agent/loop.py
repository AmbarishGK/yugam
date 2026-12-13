"""The agent loop: think -> call a tool -> read the result -> repeat.

    task text
       |
    planner LLM (Nebius or mock)  <---------------------+
       |  tool call                                      |
    ToolRegistry -> Skills -> Robot -> SafetyGuard -> backend (sim / real)
       |  JSON result (+ camera images saved to runs/)   |
       +-------------------------------------------------+

Stops when the planner calls finish, or after max_steps. The final
"success" reported by the harness comes from the last verify results, not
from the model.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Optional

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

    def to_dict(self):
        return self.__dict__.copy()


class Agent:
    def __init__(self, llm: LLMClient, tools: ToolRegistry, robot, log: Optional[RunLog] = None,
                 max_steps: int = 40):
        self.llm = llm
        self.tools = tools
        self.robot = robot
        self.log = log or RunLog(enabled=False)
        self.max_steps = max_steps

    def system_prompt(self) -> str:
        s = self.robot.spec
        ws = self.robot.guard.cfg.workspace
        p = SYSTEM_PROMPT.format(
            arm_name=s.name, dof=s.dof, joint_names=", ".join(s.joint_names),
            gripper="with a parallel gripper" if s.gripper else "no gripper",
            ws_x=f"{ws.lo[0]}..{ws.hi[0]}", ws_y=f"{ws.lo[1]}..{ws.hi[1]}", ws_z=f"{ws.lo[2]}..{ws.hi[2]}")
        if not getattr(self.llm, "native_tools", True):
            p += TEXT_TOOL_FORMAT + "\n".join(
                f"- {t.name}: {t.description} args schema: {json.dumps(t.parameters['properties'])}"
                for t in self.tools.tools.values())
        return p

    def run(self, task: str) -> AgentResult:
        t0 = time.time()
        msgs: list[dict] = [{"role": "system", "content": self.system_prompt()},
                            {"role": "user", "content": task}]
        self.log.event("task", task=task, llm=getattr(self.llm, "name", "?"), arm=self.robot.spec.summary())
        self.log.say(f"\n[task] {task}   (planner: {getattr(self.llm, 'name', '?')}, arm: "
                     f"{self.robot.spec.name}, {self.robot.dof} joints)")
        counts: dict[str, int] = {}
        verifies: dict[str, bool] = {}
        tokens = {"prompt_tokens": 0, "completion_tokens": 0}
        steps = 0
        nudged = False
        for steps in range(1, self.max_steps + 1):
            native_before = getattr(self.llm, "native_tools", True)
            turn = self.llm.chat(msgs, self.tools.schemas())
            if native_before and not getattr(self.llm, "native_tools", True):
                msgs[0]["content"] = self.system_prompt()  # switched to text tool format
            for k, v in (turn.usage or {}).items():
                tokens[k] = tokens.get(k, 0) + (v or 0)
            if turn.content:
                self.log.say(f"[think] {turn.content.strip()[:300]}")
            self.log.event("llm", content=turn.content, tool_calls=[c.__dict__ for c in turn.tool_calls],
                           usage=turn.usage)
            if not turn.tool_calls:
                if nudged:
                    break
                nudged = True
                msgs.append({"role": "assistant", "content": turn.content or ""})
                msgs.append({"role": "user", "content": "Please continue by calling a tool, or call finish."})
                continue
            native = getattr(self.llm, "native_tools", True)
            msgs.append(turn.to_message() if native else {"role": "assistant", "content": turn.content or
                                                          json.dumps({"tool": turn.tool_calls[0].name,
                                                                      "args": turn.tool_calls[0].args})})
            for call in turn.tool_calls:
                counts[call.name] = counts.get(call.name, 0) + 1
                self.log.say(f"[tool] {call.name}({json.dumps(call.args)[:160]})")
                result = self.tools.call(call.name, call.args)
                self.log.event("tool", name=call.name, args=call.args, result=result)
                self.log.say(f"   -> {_brief(result)}")
                if call.name == "verify" and "success" in result:
                    verifies[f"{call.args.get('object_name')}->{call.args.get('target')}"] = bool(result["success"])
                if native:
                    msgs.append({"role": "tool", "tool_call_id": call.id, "content": short(result)})
                else:
                    msgs.append({"role": "user", "content": f"Result of {call.name}: {short(result)}"})
            if self.tools.finished is not None:
                break

        fin = self.tools.finished
        verified = None
        if verifies:
            verified = all(verifies.values())
        res = AgentResult(task=task, finished=fin is not None,
                          claimed_success=None if fin is None else fin["success"],
                          verified_success=verified, summary=(fin or {}).get("summary", "did not finish"),
                          steps=steps, tool_calls=counts, safety_blocks=self.robot.guard.blocked_count,
                          llm_tokens=tokens, wall_time_s=round(time.time() - t0, 2), run_dir=str(self.log.dir))
        self.log.event("result", **res.to_dict())
        flag = "" if res.claimed_success == verified or verified is None else "  (model claim and camera check disagree!)"
        self.log.say(f"[done] claimed={res.claimed_success} verified={verified} steps={steps} "
                     f"blocks={res.safety_blocks}{flag}\n       {res.summary}")
        return res


def _brief(r: dict) -> str:
    if not isinstance(r, dict):
        return str(r)[:200]
    keep = {k: r[k] for k in ("ok", "success", "message", "holding", "reasons", "name", "position_m") if k in r}
    if "objects" in r:
        keep["objects"] = [f"{o['name']}@{o['position_m']}" for o in r["objects"]]
    return json.dumps(keep, default=str)[:300]
