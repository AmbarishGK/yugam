"""One place to build the full stack: robot backend + safety + skills + tools + planner."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .agent.loop import Agent, AgentResult
from .agent.tools import ToolRegistry, build_tools
from .config import Settings
from .llm.client import LLMClient
from .policies.base import PolicyRegistry, default_policies
from .robot.arm import Robot
from .robot.spec import load_arm
from .runlog import RunLog
from .safety.guard import Box, SafetyConfig
from .skills.manipulation import Skills


@dataclass
class Harness:
    robot: Robot
    skills: Skills
    tools: ToolRegistry
    log: RunLog
    policies: PolicyRegistry
    settings: Settings

    def agent(self, llm: LLMClient, max_steps: int = 40) -> Agent:
        return Agent(llm, self.tools, self.robot, self.log, max_steps)

    def run(self, task: str, llm: LLMClient, max_steps: int = 40) -> AgentResult:
        res = self.agent(llm, max_steps).run(task)
        return res

    def close(self, save_video: bool = True) -> Optional[str]:
        path = None
        frames = getattr(self.robot.backend, "frames", None)
        if save_video and frames:
            path = self.log.video(frames)
        self.robot.backend.close()
        self.log.close()
        return path


def make_llm(kind: str, settings: Settings, model: Optional[str] = None) -> LLMClient:
    if kind == "mock":
        from .llm.mock import MockPlanner
        return MockPlanner()
    if kind in ("nebius", "openai"):
        from .llm.client import NebiusClient
        return NebiusClient(settings, model=model)
    raise ValueError(f"unknown llm '{kind}' (use mock or nebius)")


def build(arm: str = "arm6", backend: str = "sim", *, seed: int = 0, chaos_drop: float = 0.0,
          assist_grasp: bool = True, keep_out: Optional[list[Box]] = None, use_vlm: bool = False,
          settings: Optional[Settings] = None, task_name: str = "", log: bool = True, quiet: bool = False,
          record: bool = True, require_approval: bool = False, hw_kwargs: Optional[dict] = None) -> Harness:
    settings = settings or Settings.from_env()
    spec = load_arm(arm)
    safety = SafetyConfig(keep_out=list(keep_out or []), require_approval=require_approval)
    if backend == "sim":
        from .robot.sim_mujoco import MujocoArm, SceneConfig
        be = MujocoArm(spec, SceneConfig(seed=seed, keep_out=safety.keep_out), assist_grasp=assist_grasp,
                       chaos_drop=chaos_drop, record_camera="front" if record else None)
    elif backend == "so101":
        from .robot.hardware import LeRobotSO101
        be = LeRobotSO101(spec, **(hw_kwargs or {}))
    elif backend == "ros2":
        from .robot.hardware import ROS2Arm
        be = ROS2Arm(spec, **(hw_kwargs or {}))
    else:
        raise ValueError(f"unknown backend {backend} (sim, so101, ros2)")
    robot = Robot(be, safety)
    runlog = RunLog(settings.runs_dir, task_name, enabled=log, quiet=quiet)
    vlm = None
    if use_vlm:
        from .llm.client import NebiusClient
        from .perception.vlm import VLMPerception
        vlm = VLMPerception(NebiusClient(settings, model=settings.vlm_model), settings.vlm_model)
    skills = Skills(robot, runlog, vlm)
    policies = default_policies()
    tools = build_tools(skills, policies)
    return Harness(robot, skills, tools, runlog, policies, settings)
