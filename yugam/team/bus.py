"""Shared channel and shared board for a team of arms.

MessageBus: arms send short messages to each other (or to "all"). A
message has text for the model and optional data (for example the 3D
position where the sender sees the object).

TeamBoard: shared state every arm can read with team_status: who is in the
team, what each arm holds, where each tool is, each arm's own status line,
and the latest objects any arm has seen with the cameras (world frame).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Message:
    id: int
    sender: str
    to: str
    text: str
    data: dict = field(default_factory=dict)
    t: float = 0.0

    def to_dict(self):
        return {"id": self.id, "from": self.sender, "to": self.to, "text": self.text, "data": self.data,
                "t": round(self.t, 2)}


class MessageBus:
    def __init__(self, members: list[str], log=None):
        self.members = list(members)
        self.log = log
        self.messages: list[Message] = []
        self.read: dict[str, set[int]] = {m: set() for m in members}
        self.t0 = time.time()

    def send(self, sender: str, to: str, text: str, data: Optional[dict] = None) -> dict:
        if to != "all" and to not in self.members:
            return {"ok": False, "message": f"unknown team member '{to}'. Members: {self.members}"}
        if to == sender:
            return {"ok": False, "message": "you cannot send a message to yourself"}
        m = Message(len(self.messages) + 1, sender, to, str(text), dict(data or {}), time.time() - self.t0)
        self.messages.append(m)
        if self.log:
            self.log.event("message", **m.to_dict())
            self.log.say(f"   [msg {sender} -> {to}] {text}")
        return {"ok": True, "message": f"sent to {to}", "id": m.id}

    def poll(self, me: str, sender: Optional[str] = None) -> Optional[Message]:
        """Oldest unread message for me (optionally only from one sender); marks it read."""
        for m in self.messages:
            if m.id in self.read[me] or m.sender == me or m.to not in (me, "all"):
                continue
            if sender and m.sender != sender:
                continue
            self.read[me].add(m.id)
            return m
        return None

    def recent(self, n: int = 8) -> list[dict]:
        return [m.to_dict() for m in self.messages[-n:]]


class TeamBoard:
    def __init__(self, robots: dict, bus: MessageBus):
        self.robots = robots          # name -> Robot
        self.bus = bus
        self.status: dict[str, str] = {n: "starting" for n in robots}
        self.objects: dict[str, dict] = {}

    def set_status(self, name: str, text: str):
        self.status[name] = text

    def update_objects(self, seen_by: str, objects: list[dict]):
        t = round(time.time() - self.bus.t0, 2)
        for o in objects:
            self.objects[o["name"]] = {**o, "seen_by": seen_by, "t": t}

    def snapshot(self, me: Optional[str] = None) -> dict:
        arms = {}
        for n, rb in self.robots.items():
            st = rb.state()
            arms[n] = {"you": n == me, "joints": rb.dof, "base_m": [round(float(x), 3) for x in rb.spec.base_xyz],
                       "tool_pos_m": st["tool_pos_m"], "holding": st["holding"], "status": self.status[n]}
        return {"ok": True, "arms": arms, "objects_seen": list(self.objects.values()),
                "recent_messages": self.bus.recent()}
