"""Tool registry: the list of actions the LLM can call, with JSON schemas.

The same registry is used by the agent loop (OpenAI style function calling).
"""
from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass
from typing import Any, Callable, Optional

from ..policies.base import PolicyRegistry
from ..skills.manipulation import Skills


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., dict]

    def schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


def _obj(props: dict, required: Optional[list] = None) -> dict:
    return {"type": "object", "properties": props, "required": required or []}


class ToolRegistry:
    def __init__(self):
        self.tools: dict[str, Tool] = {}
        self.finished: Optional[dict] = None
        self.thought: str = ""   # planner text of the current turn

    def add(self, name, description, parameters, fn):
        self.tools[name] = Tool(name, description, parameters, fn)

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    def names(self) -> set[str]:
        return set(self.tools)

    def call(self, name: str, args: dict) -> dict:
        if name not in self.tools:
            return {"ok": False, "message": f"unknown tool '{name}'. Available: {sorted(self.tools)}"}
        t0 = time.time()
        try:
            out = self.tools[name].fn(**(args or {}))
        except TypeError as e:
            out = {"ok": False, "message": f"bad arguments for {name}: {e}"}
        except Exception as e:  # noqa: BLE001
            out = {"ok": False, "message": f"{name} raised {type(e).__name__}: {e}",
                   "trace": traceback.format_exc(limit=2)[-400:]}
        if isinstance(out, dict):
            out.setdefault("elapsed_s", round(time.time() - t0, 2))
        return out


def build_tools(skills: Skills, policies: Optional[PolicyRegistry] = None) -> ToolRegistry:
    reg = ToolRegistry()
    rb = skills.robot

    reg.add("get_robot_info",
            "Robot description and current state: number of joints, joint names and limits, tool position, "
            "gripper width, what it is holding, cameras, and safety limits.",
            _obj({}),
            lambda: {"ok": True, "spec": rb.spec.summary(), "state": rb.state(),
                     "cameras": rb.backend.camera_names(),
                     "safety": {"workspace_box": [rb.guard.cfg.workspace.lo, rb.guard.cfg.workspace.hi],
                                "keep_out_zones": [z.name for z in rb.guard.cfg.keep_out],
                                "min_tool_z_m": rb.guard.cfg.min_tool_z}})

    reg.add("look",
            "Take a camera picture and detect objects. Returns each object with name, kind (cube or tray), "
            "color and 3D position in meters. Call this first, and again after the scene changes.",
            _obj({"camera": {"type": "string", "description": "camera name, default overhead"}}),
            lambda camera=None: skills.look(camera))

    reg.add("describe_scene",
            "Ask the vision language model about the camera image (free text). Use for questions the "
            "detector cannot answer, like 'is anything blocking the tray?'.",
            _obj({"question": {"type": "string"}, "camera": {"type": "string"}}),
            lambda question="", camera=None: skills.describe_scene(question, camera))

    reg.add("locate",
            "Find one object by name or description and return its 3D position. Uses the color detector, "
            "then the vision language model for anything else (for example 'the small object near the tray').",
            _obj({"description": {"type": "string"}, "camera": {"type": "string"}}, ["description"]),
            lambda description, camera=None: skills.locate(description, camera))

    reg.add("pick",
            "Pick up an object by name (from look). Opens gripper, hovers, goes down, grasps and lifts. "
            "Returns ok=false if the gripper is empty after lifting.",
            _obj({"object_name": {"type": "string"}, "grip": {"type": "string", "enum": ["normal", "firm"],
                           "description": "normal (default) or firm: squeezes harder and holds better. "
                                          "Use firm when a lesson says this object slipped before."}}, ["object_name"]),
            lambda object_name, grip="normal": skills.pick(object_name, grip))

    reg.add("place",
            "Place the held object on a target: a tray or cube name, or a position [x, y, z] in meters.",
            _obj({"target": {"description": "object name, or [x, y, z]",
                             "anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "number"}}]}},
                 ["target"]),
            lambda target: skills.place(target))

    reg.add("verify",
            "Check with the camera that an object now sits on / at a target. Always call this before you "
            "report success. Returns success true or false with the measured distance.",
            _obj({"object_name": {"type": "string"},
                  "target": {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "number"}}]}},
                 ["object_name", "target"]),
            lambda object_name, target: skills.verify(object_name, target))

    reg.add("diagnose",
            "Use after a step fails (empty gripper, verify false). Looks with the cameras and asks the vision "
            "model where the object is now and what went wrong. Returns where it is and what to try next.",
            _obj({"object_name": {"type": "string"}}, ["object_name"]),
            lambda object_name: skills.diagnose(object_name))

    reg.add("move_to",
            "Move the tool (point between the fingertips) to x, y, z meters in the robot base frame. "
            "top_down=true keeps the gripper pointing down. Every move is checked by the safety guard.",
            _obj({"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"},
                  "top_down": {"type": "boolean"}, "linear": {"type": "boolean",
                                                              "description": "straight line path"}},
                 ["x", "y", "z"]),
            lambda x, y, z, top_down=True, linear=False: skills.move_to(x, y, z, top_down, linear))

    reg.add("move_joints",
            f"Move all {rb.dof} joints to target angles in degrees, in the order {rb.spec.joint_names}.",
            _obj({"joints_deg": {"type": "array", "items": {"type": "number"},
                                 "minItems": rb.dof, "maxItems": rb.dof}}, ["joints_deg"]),
            lambda joints_deg: skills.move_joints(joints_deg))

    reg.add("open_gripper", "Open the gripper fully (drops anything held).", _obj({}),
            lambda: rb.open_gripper())
    reg.add("close_gripper", "Close the gripper. Reports if it stopped on an object.", _obj({}),
            lambda: rb.close_gripper())
    reg.add("go_home", "Move the arm to its safe home pose, out of the camera view.", _obj({}),
            lambda: skills.home())

    if policies is not None and policies.names():
        reg.add("run_policy",
                "Run a learned or scripted policy (for example a VLA) for a few seconds. "
                f"Available: {policies.describe()}",
                _obj({"name": {"type": "string"}, "instruction": {"type": "string"},
                      "seconds": {"type": "number"}}, ["name"]),
                lambda name, instruction="", seconds=5.0: policies.run(name, rb, instruction, seconds))

    def finish(success: bool, summary: str = ""):
        reg.finished = {"success": bool(success), "summary": summary}
        return {"ok": True, "message": "task closed"}

    reg.add("finish",
            "Call once when the task is done or cannot be done. success must match what verify measured.",
            _obj({"success": {"type": "boolean"}, "summary": {"type": "string"}}, ["success", "summary"]),
            finish)
    return reg


def short(result: Any, limit: int = 3000) -> str:
    s = json.dumps(result, default=str)
    return s if len(s) <= limit else s[:limit] + "...(cut)"
