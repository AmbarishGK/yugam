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


# ---------------------------------------------------------------------- teams
@dataclass
class TeamHarness:
    world: object
    robots: dict
    skills: dict
    tools: dict
    bus: object
    board: object
    log: RunLog
    settings: Settings
    roles: dict
    handover_point: tuple

    def team(self, llms: dict, max_steps: int = 30, max_rounds: int = 80):
        from .team.runner import Team, team_prompt
        members = list(self.robots)
        agents = {n: Agent(llms[n], self.tools[n], self.robots[n], self.log, max_steps, name=n,
                           extra_prompt=team_prompt(n, members, self.robots[n].spec.base_xyz, self.roles.get(n, "")))
                  for n in members}
        return Team(agents, self.bus, self.board, self.log, max_rounds)

    def run(self, task: str, llm: str = "mock", model: Optional[str] = None, max_steps: int = 30):
        llms = make_team_llms(llm, list(self.robots), self.roles, self.settings, model)
        res = self.team(llms, max_steps).run(task)
        return res

    def close(self, save_video: bool = True) -> Optional[str]:
        path = self.log.video(self.world.frames) if save_video and getattr(self.world, "frames", None) else None
        self.world.close()
        self.log.close()
        return path


def make_team_llms(kind: str, members: list[str], roles: dict, settings: Settings,
                   model: Optional[str] = None) -> dict:
    if kind == "mock":
        from .llm.mock_team import MockGiver, MockReceiver
        out = {}
        for n in members:
            partner = next(m for m in members if m != n)
            out[n] = MockGiver(n, partner) if roles.get(n) == "giver" else MockReceiver(n, partner)
        return out
    return {n: make_llm(kind, settings, model) for n in members}


def build_team(arms=("arm6", "arm6"), names=("A", "B"), *, gap: float = 0.75, seed: int = 0,
               settings: Optional[Settings] = None, task_name: str = "handover", log: bool = True,
               quiet: bool = False, record: bool = True, chaos_drop: float = 0.0,
               roles: Optional[dict] = None) -> TeamHarness:
    """Two arms facing each other across a table, gap meters apart (base to base)."""
    import numpy as np

    from .robot.sim_mujoco import MujocoWorld, handover_scene
    from .team.bus import MessageBus, TeamBoard
    from .team.tools import add_team_tools

    if len(arms) != 2 or len(names) != 2:
        raise ValueError("the handover scene has exactly two arms")
    settings = settings or Settings.from_env()
    specs = [load_arm(arms[0]).placed((0, 0, 0), 0.0, names[0]),
             load_arm(arms[1]).placed((gap, 0, 0), np.pi, names[1])]
    prefixes = [f"{n.lower()}_" for n in names]
    world = MujocoWorld(list(zip(prefixes, specs)), handover_scene(seed=seed, gap=gap),
                        chaos_drop=chaos_drop, record_camera="front" if record else None)
    runlog = RunLog(settings.runs_dir, task_name, enabled=log, quiet=quiet)
    robots = {n: Robot(world.arm(p), SafetyConfig()) for n, p in zip(names, prefixes)}
    for n, rb in robots.items():   # each guard knows where the other arms are
        rb.guard.cfg.other_arms = [o.link_points for m, o in robots.items() if m != n]
    bus = MessageBus(list(names), runlog)
    board = TeamBoard(robots, bus)
    hp = (gap / 2, 0.0, 0.22)
    skills, tools = {}, {}
    for n, rb in robots.items():
        sk = Skills(rb, runlog)
        skills[n] = sk
        tools[n] = add_team_tools(build_tools(sk, default_policies()), n, sk, bus, board, hp)
    roles = roles or {names[0]: "giver", names[1]: "receiver"}
    return TeamHarness(world, robots, skills, tools, bus, board, runlog, settings, roles, hp)
