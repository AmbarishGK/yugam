"""Extra tools an arm gets when it works in a team."""
from __future__ import annotations

from typing import Optional

from ..agent.tools import ToolRegistry, _obj
from ..skills.manipulation import Skills
from .bus import MessageBus, TeamBoard


def add_team_tools(reg: ToolRegistry, me: str, skills: Skills, bus: MessageBus, board: TeamBoard,
                   handover_point) -> ToolRegistry:
    others = [m for m in bus.members if m != me]

    def send_message(to: str, text: str, data: Optional[dict] = None):
        board.set_status(me, text[:80])
        return bus.send(me, to, text, data)

    def wait_for_message(from_arm: Optional[str] = None):
        def poll():
            m = bus.poll(me, from_arm or None)
            return None if m is None else {"ok": True, **m.to_dict()}
        board.set_status(me, f"waiting for a message{' from ' + from_arm if from_arm else ''}")
        return {"_wait": poll}

    reg.add("send_message",
            f"Send a short message to another arm in your team ({', '.join(others)}) or to 'all'. Say what "
            "you see and what you will do next. data can carry numbers, like a position.",
            _obj({"to": {"type": "string", "enum": others + ["all"]}, "text": {"type": "string"},
                  "data": {"type": "object"}}, ["to", "text"]),
            send_message)
    reg.add("wait_for_message",
            "Pause until another arm sends you a message, then return it. Use it whenever you need the other "
            "arm to finish a step first.",
            _obj({"from_arm": {"type": "string", "enum": others}}),
            wait_for_message)
    reg.add("team_status",
            "Shared team view: every arm's base, tool position, what it holds and status, the objects any arm "
            "has seen (world frame), and recent messages.",
            _obj({}), lambda: board.snapshot(me))

    # shared scene: every look updates the board
    look_fn = reg.tools["look"].fn

    def look(camera=None):
        r = look_fn(camera)
        if r.get("ok"):
            board.update_objects(me, r.get("objects", []))
        return r
    reg.tools["look"].fn = look

    skills.handover_point = tuple(handover_point)
    reg.add("locate_3d",
            "Find a colored object anywhere, also in the air or in another gripper, by combining all the "
            "fixed cameras. Returns its center in the world frame.",
            _obj({"object_name": {"type": "string"}}, ["object_name"]),
            lambda object_name: skills.locate_3d(object_name))
    reg.add("present",
            "Giver: hold the object you are carrying still at the shared handover point "
            f"{[round(x, 3) for x in handover_point]} so another arm can take it.",
            _obj({}), lambda: skills.present())
    reg.add("receive",
            "Receiver: find the object another arm is holding with YOUR OWN camera view (do not use positions "
            "from messages), reach its center from the side with fingers turned 90 degrees to the giver's, "
            "and close. Returns ok=true if you now hold it.",
            _obj({"object_name": {"type": "string"}, "grip": {"type": "string", "enum": ["normal", "firm"],
                           "description": "normal (default) or firm: squeezes harder and holds better. "
                                          "Use firm when a lesson says this object slipped before."}}, ["object_name"]),
            lambda object_name, grip="normal": skills.receive(object_name, grip))
    def check_partner_grip(object_name: str, partner: Optional[str] = None):
        name = partner or (others[0] if others else None)
        if name not in board.robots:
            return {"ok": False, "message": f"unknown arm '{name}'"}
        return skills.cube_in_gripper(object_name, board.robots[name])

    reg.add("check_partner_grip",
            "Giver: use the fixed cameras to check that the object is really between the other arm's fingers. "
            "Call this after the receiver says it has the object and before you let go. Do not release if "
            "in_gripper is false.",
            _obj({"object_name": {"type": "string"}, "partner": {"type": "string", "enum": others}},
                 ["object_name"]),
            check_partner_grip)
    reg.add("release_and_retreat",
            "Open your gripper and move back a little. Giver: only do this after the receiver says it holds "
            "the object AND check_partner_grip says in_gripper is true.",
            _obj({}), lambda: skills.release_and_retreat())
    return reg
