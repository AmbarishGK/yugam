"""Team runner: several arm agents take turns on one shared world.

Each arm has its own planner (LLM), its own tools and its own safety guard.
The guards know where the other arms are, so no arm can move into another.
The arms talk through the MessageBus and share what the cameras see through
the TeamBoard.

Turn taking: every round, each agent that is not done does one planner
step. An agent that is waiting for a message is skipped (no LLM call) until
a message arrives. If every agent that is still going is waiting, nobody
can send anything, so the oldest wait times out.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from ..agent.loop import Agent, AgentResult


TEAM_PROMPT = """
You are arm "{me}" in a team of robot arms: {members}. Your base is at {base} (world frame).
You only move your own arm. The other arms have their own planners.
All positions are in one shared world frame (meters, z up, table top z = 0).
Talk to the other arms with send_message and wait_for_message. Keep messages short and say what you
see (with positions) and what you will do next. Use team_status to see where the other arms are.
Your role: {role}.
{role_help}
The safety guard keeps you away from the other arms. If it blocks a move, tell the other arm and try
another way, do not try to get around it.
"""

ROLE_HELP = {
    "giver": "Hand over protocol for the giver: look, pick the object, present it at the handover point, "
             "send 'ready' to the receiver, wait for the receiver to say it holds the object, then "
             "check_partner_grip; only if in_gripper is true call release_and_retreat, send 'released', go_home and finish.",
    "receiver": "Hand over protocol for the receiver: wait for the giver to say 'ready', receive the object "
                "(receive finds it with your own cameras; do not trust positions in messages), "
                "send that you hold it, wait for 'released', then do the rest of the task (for example place "
                "it and verify), and finish.",
    "sorter": "Sorting protocol: sort only the parts named in your own task, into the bins it names, "
              "verify each one with the camera, then go_home to park and finish. Leave the other arm's parts alone "
              "and keep out of its side of the table.",
    "": "Agree with the other arms on who does what, then do your part.",
}


@dataclass
class TeamResult:
    task: str
    success: Optional[bool]
    agents: dict = field(default_factory=dict)
    messages: list = field(default_factory=list)
    rounds: int = 0
    timeouts: int = 0
    wall_time_s: float = 0.0
    video: Optional[str] = None

    def to_dict(self):
        d = self.__dict__.copy()
        d["agents"] = {k: v.to_dict() for k, v in self.agents.items()}
        return d


class Team:
    def __init__(self, agents: dict[str, Agent], bus, board, log, max_rounds: int = 80):
        self.agents = agents
        self.bus = bus
        self.board = board
        self.log = log
        self.max_rounds = max_rounds

    def run(self, task: str, per_agent_task: Optional[dict[str, str]] = None) -> TeamResult:
        t0 = time.time()
        self.log.say(f"\n[team task] {task}")
        for n, a in self.agents.items():
            a.start((per_agent_task or {}).get(n, task))
        timeouts = 0
        rounds = 0
        for rounds in range(1, self.max_rounds + 1):
            progressed = False
            for n, a in self.agents.items():
                if a.status == "done":
                    continue
                st = a.step()
                if st != "waiting":
                    progressed = True
                if st == "done":
                    self.board.set_status(n, "finished")
            live = [a for a in self.agents.values() if a.status != "done"]
            if not live:
                break
            if not progressed and all(a.status == "waiting" for a in live):
                live[0].give_up_wait("timed out: every arm is waiting, nobody can send a message")
                timeouts += 1
        results = {n: a.result() for n, a in self.agents.items()}
        verified = [r.verified_success for r in results.values() if r.verified_success is not None]
        claimed = [r.claimed_success for r in results.values()]
        if any(c is False for c in claimed) or (verified and not all(verified)):
            success = False
        elif verified:
            success = True
        else:
            success = None   # nobody checked with the camera
        res = TeamResult(task=task, success=success, agents=results, messages=self.bus.recent(100),
                         rounds=rounds, timeouts=timeouts, wall_time_s=round(time.time() - t0, 2))
        self.log.event("team_result", **res.to_dict())
        self.log.say(f"[team done] success={success} (camera checked) rounds={rounds} "
                     f"messages={len(self.bus.messages)} timeouts={timeouts}")
        return res


def team_prompt(me: str, members: list[str], base, role: str) -> str:
    return TEAM_PROMPT.format(me=me, members=", ".join(members), base=[round(float(x), 3) for x in base],
                              role=role or "decide with the team", role_help=ROLE_HELP.get(role, ROLE_HELP[""]))
