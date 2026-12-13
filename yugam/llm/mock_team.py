"""Rule based planners for the two arm handover, so the team demo runs offline.

They use the same tools and messages a real LLM would use. Swap them for
NebiusClient to let real models plan and talk.
"""
from __future__ import annotations

import json
import re
from typing import Optional

from .client import AssistantTurn, LLMClient, ToolCall
from .mock import COLORS


def parse_handover(task: str) -> tuple[str, Optional[str]]:
    """Object and target from the task text. Knows the cube scene (red cube, blue tray) and the
    industrial cell (red part, fixture, reject tray)."""
    t = task.lower()
    m = next((re.search(rf"\b{c} (cube|block|part)", t) for c in COLORS if re.search(rf"\b{c} (cube|block|part)", t)),
             None)
    if m:
        color, word = m.group(0).split()
        obj = f"{color}_{'part' if word == 'part' else 'cube'}"
    else:
        obj = "red_part" if "part" in t else "red_cube"
    if "fixture" in t:
        return obj, "fixture"
    if "reject" in t:
        return obj, "reject_tray"
    m = re.search(r"(?:on|in|into|onto|to) (?:the )?(\w+) tray", t)
    tray = f"{m.group(1)}_tray" if m and m.group(1) in COLORS else None
    return obj, tray


def _last_result(messages) -> dict:
    last = messages[-1]
    if last["role"] == "tool":
        try:
            return json.loads(last["content"])
        except Exception:  # noqa: BLE001
            return {}
    return {}


def _has_tool(tools, name: str) -> bool:
    return any((t.get("function") or {}).get("name") == name for t in (tools or []))


def grip_from_lessons(r: dict) -> tuple[str, str]:
    """Grip to use, and the reason, from a lessons_for result."""
    for les in r.get("lessons") or []:
        g = (les.get("advice") or {}).get("grip")
        if g:
            return g, f"A lesson from my self-review ({les.get('confidence', 0):.2f} sure) says: {les['text']}"
    return "normal", "No lesson about this grasp yet, so a normal grip."


class _Scripted(LLMClient):
    native_tools = True

    def __init__(self, me: str, partner: str):
        self.me, self.partner = me, partner
        self.phase = "start"
        self.retries = 0
        self.rescues = 0
        self.grip = "normal"
        self.grip_why = ""
        self.lesson_checked = False

    def _call(self, name, content="", **args) -> AssistantTurn:
        return AssistantTurn(content=content, tool_calls=[ToolCall(name, args)])


class MockGiver(_Scripted):
    name = "mock-giver"

    def chat(self, messages, tools=None) -> AssistantTurn:
        task = next(m["content"] for m in messages if m["role"] == "user")
        obj, _ = parse_handover(task)
        r = _last_result(messages)
        p = self.phase
        if p == "start":
            self.phase = "memory"
            return self._call("get_robot_info", "Checking my arm.")
        reasoning = _has_tool(tools, "lessons_for")
        if p == "memory":
            self.phase = "belief" if reasoning else "look"
            return self._call("past_runs", "Checking what I remember from earlier runs.")
        if p == "belief":
            self.phase = "look"
            return self._call("what_do_i_believe", f"Before I act: how sure am I where the {obj} is?",
                              object_name=obj)
        if p == "look":
            self.phase = "pick"
            return self._call("look", "Looking at the table.")
        if p == "pick":
            seen = [o["name"] for o in r.get("objects", [])]
            if obj not in seen:
                self.phase = "end"
                self.phase = "done"
                return self._call("finish", f"I cannot see {obj}.", success=False, summary=f"{obj} not visible")
            if reasoning and not self.lesson_checked:
                self.lesson_checked = True
                self.phase = "lesson_pick"
                return self._call("lessons_for", f"I can see the {obj}. Do earlier runs teach me anything about "
                                  f"grasping it?", object_name=obj, action="grasp")
            self.phase = "after_pick"
            if reasoning:
                return self._call("pick", f"Picking {obj} with a {self.grip} grip. {self.grip_why} "
                                  f"I expect to hold it after the lift.", object_name=obj, grip=self.grip)
            return self._call("pick", f"Picking {obj}.", object_name=obj)
        if p == "lesson_pick":
            self.grip, self.grip_why = grip_from_lessons(r)
            self.phase = "after_pick"
            return self._call("pick", f"Picking {obj} with a {self.grip} grip. {self.grip_why} "
                              f"I expect to hold it after the lift.", object_name=obj, grip=self.grip)
        if p == "after_pick":
            if not r.get("ok"):
                if self.retries < 2:
                    self.retries += 1
                    self.phase = "giver_rescue"
                    return self._call("diagnose", f"The pick failed. Asking the cameras where the {obj} went.",
                                      object_name=obj)
                self.phase = "tell_fail"
                return self._call("send_message", "I could not pick it.", to=self.partner,
                                  text=f"I could not pick the {obj}. Stopping.")
            self.phase = "after_present"
            return self._call("present", "Holding it at the handover point.")
        if p == "giver_rescue":
            self.phase = "pick"
            return self._call("look", f"It is {r.get('where')}. Looking again to pick it up.")
        if p == "tell_fail":
            self.phase = "done"
            return self._call("finish", "Stopping.", success=False, summary=f"could not pick {obj}")
        if p == "after_present":
            if not r.get("ok") and "nothing in the gripper" in str(r.get("message")) and self.retries < 2:
                self.retries += 1
                self.phase = "giver_rescue"
                return self._call("diagnose", "I dropped it on the way. Finding out where it is.", object_name=obj)
            if not r.get("ok"):
                self.phase = "tell_fail"
                return self._call("send_message", "I cannot reach the handover point.", to=self.partner,
                                  text=f"I cannot reach the handover point: {r.get('message')}")
            self.phase = "wait_got"
            return self._call("send_message", "Telling my partner where it is.", to=self.partner,
                              text=f"ready: I am holding the {obj} at the handover point, take it",
                              data={"object": obj, "seen_at_m": r.get("object_seen_at_m")})
        if p == "wait_got":
            self.phase = "after_wait"
            return self._call("wait_for_message", "Waiting until my partner holds it.", from_arm=self.partner)
        if p == "after_wait":
            text = str(r.get("text", "")).lower()
            if r.get("ok") and text.startswith("got it"):
                self.phase = "after_check"
                return self._call("check_partner_grip", "My partner says it has it. Checking with the cameras first.",
                                  object_name=obj, partner=self.partner)
            if r.get("ok") and "retry" in text:
                self.phase = "wait_got"
                return self._call("present", "Presenting again.")
            self.phase = "done"
            return self._call("finish", "No good answer, stopping while still holding it.", success=False,
                              summary=f"handover not confirmed: {r.get('text') or r.get('message')}")
        if p == "after_check":
            if not r.get("in_gripper"):
                self.phase = "refused"
                return self._call("send_message", "The cameras do not confirm it, I keep holding.", to=self.partner,
                                  text=f"cameras do not show the {obj} in your gripper, I am NOT letting go")
            self.phase = "after_release"
            return self._call("release_and_retreat", "The cameras confirm it. Letting go.")
        if p == "refused":
            self.phase = "done"
            return self._call("finish", "Stopping while still holding it.", success=False,
                              summary="partner said it had the object, but the cameras did not confirm it")
        if p == "after_release":
            self.phase = "home"
            return self._call("send_message", "Telling my partner it can move.", to=self.partner,
                              text=f"released the {obj}, it is all yours")
        if p == "home":
            self.phase = "finish"
            return self._call("go_home", "Going home, out of the way.")
        self.phase = "done"
        return self._call("finish", "My part is done.", success=True,
                          summary=f"picked {obj} and handed it to {self.partner}")


class MockReceiver(_Scripted):
    name = "mock-receiver"

    def chat(self, messages, tools=None) -> AssistantTurn:
        task = next(m["content"] for m in messages if m["role"] == "user")
        obj, tray = parse_handover(task)
        r = _last_result(messages)
        p = self.phase
        if p == "start":
            self.phase = "wait_ready"
            return self._call("get_robot_info", "Checking my arm.")
        if p == "wait_ready":
            self.phase = "after_ready"
            return self._call("wait_for_message", "Waiting for my partner to present the object.",
                              from_arm=self.partner)
        if p == "after_ready":
            if not (r.get("ok") and "ready" in str(r.get("text", "")).lower()):
                self.phase = "done"
                return self._call("finish", "My partner could not give it to me.", success=False,
                                  summary=f"no handover: {r.get('text') or r.get('message')}")
            self.phase = "take"
            return self._call("recall", f"Checking the shared memory: where was the {obj} last seen?",
                              object_name=obj)
        reasoning = _has_tool(tools, "lessons_for")
        if p == "take" and reasoning and not self.lesson_checked:
            self.lesson_checked = True
            self.phase = "take_lesson"
            return self._call("lessons_for", f"Before I grasp the {obj}: what did earlier runs teach me?",
                              object_name=obj, action="grasp")
        if p == "take_lesson":
            self.grip, self.grip_why = grip_from_lessons(r)
            self.phase = "after_receive"
            return self._call("receive", f"Taking it from my partner with a {self.grip} grip. {self.grip_why} "
                              f"I expect to hold it.", object_name=obj, grip=self.grip)
        if p == "take":
            self.phase = "after_receive"
            return self._call("receive", "Taking it from my partner, with my own camera view.", object_name=obj)
        if p == "after_receive":
            if not r.get("ok"):
                if self.retries < 1:
                    self.retries += 1
                    self.phase = "after_receive"
                    if self.lesson_checked:
                        return self._call("receive", "Missed it, trying again.", object_name=obj, grip=self.grip)
                    return self._call("receive", "Missed it, trying again.", object_name=obj)
                self.phase = "done"
                return self._call("send_message", "I could not take it.", to=self.partner,
                                  text=f"I could not grasp the {obj}, keep holding it")
            self.phase = "wait_release"
            return self._call("send_message", "Telling my partner I have it.", to=self.partner,
                              text=f"got it: I am holding the {obj}, you can let go")
        if p == "wait_release":
            self.phase = "after_release"
            return self._call("wait_for_message", "Waiting for my partner to let go.", from_arm=self.partner)
        if p == "after_release":
            if not tray:
                self.phase = "finish_hold"
                return self._call("team_status", "No place target given, I keep holding it.")
            self.phase = "after_place"
            return self._call("place", f"Placing it on the {tray}.", target=tray)
        if p == "finish_hold":
            self.phase = "done"
            return self._call("finish", "Done.", success=True, summary=f"holding {obj} after the handover")
        if p == "after_place":
            self.phase = "after_verify"
            return self._call("verify", "Checking with the cameras.", object_name=obj, target=tray)
        if p == "after_verify" and not r.get("success") and self.rescues < 2:
            self.rescues += 1
            self.phase = "rx_look"
            return self._call("diagnose", f"Verify says no: {r.get('message')}. Finding out what happened.",
                              object_name=obj)
        if p == "rx_look":
            self.phase = "rx_pick"
            return self._call("look", f"It is {r.get('where')}. Looking again.")
        if p == "rx_pick":
            self.phase = "rx_after_pick"
            return self._call("pick", f"Picking the {obj} up again.", object_name=obj)
        if p == "rx_after_pick":
            if r.get("ok"):
                self.phase = "after_place"
                return self._call("place", f"Placing it on the {tray} again.", target=tray)
            self.phase = "after_verify"
            return self._call("verify", "Pick failed, checking where things are.", object_name=obj, target=tray)
        if p == "after_verify":
            self.phase = "done"
            ok = bool(r.get("success"))
            return self._call("finish", "Checked.", success=ok,
                              summary=f"{obj} {'is' if ok else 'is NOT'} on the {tray} after the handover")
        return self._call("finish", "Stopping.", success=False, summary="unknown state")
