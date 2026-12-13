"""One place to build the full stack: robot backend + safety + skills + tools + planner."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .agent.loop import Agent, AgentResult
from .agent.tools import ToolRegistry, build_tools
from .config import Settings
from .llm.client import LLMClient, NebiusClient
from .policies.base import PolicyRegistry, default_policies
from .robot.arm import Robot
from .robot.spec import load_arm
from .runlog import RunLog
from .safety.guard import Box, SafetyConfig
from .skills.manipulation import Skills
from .memory import Memory, add_memory_tools


def make_safety(limits: str = "default", **kw) -> SafetyConfig:
    """default: the guard as before. blupe: the RoboHouse / BluPe caps (20 deg per 100 ms) and the
    workspace box from BLUPE_WORKSPACE="x0,y0,z0,x1,y1,z1" (meters, arm base frame) if it is set."""
    import os
    if limits == "default":
        return SafetyConfig(**kw)
    if limits != "blupe":
        raise ValueError("limits must be default or blupe")
    ws = None
    raw = os.getenv("BLUPE_WORKSPACE", "").strip()
    if raw:
        v = [float(x) for x in raw.split(",")]
        if len(v) != 6:
            raise ValueError("BLUPE_WORKSPACE needs 6 numbers: x0,y0,z0,x1,y1,z1")
        ws = Box("workspace", tuple(v[:3]), tuple(v[3:]))
    return SafetyConfig.blupe(workspace=ws, **kw)


def _memory_path(memory, settings: Settings, log: bool) -> Optional[str]:
    """memory="auto": keep it in runs/memory.json (or YUGAM_MEMORY_FILE) when logs are on."""
    import os
    if memory in (None, "off", False):
        return None
    if memory == "auto":
        if not log:
            return None
        return os.getenv("YUGAM_MEMORY_FILE") or str(Path(settings.runs_dir) / "memory.json")
    return str(memory)


@dataclass
class Harness:
    robot: Robot
    skills: Skills
    tools: ToolRegistry
    log: RunLog
    policies: PolicyRegistry
    settings: Settings
    memory: Optional[Memory] = None
    scene: str = ""
    last_review: Optional[dict] = None
    default_task: str = ""

    def agent(self, llm: LLMClient, max_steps: int = 40) -> Agent:
        extra = self.memory.prompt_brief() if self.memory else ""
        return Agent(llm, self.tools, self.robot, self.log, max_steps, extra_prompt=extra)

    def run(self, task: str, llm: LLMClient, max_steps: int = 40) -> AgentResult:
        res = self.agent(llm, max_steps).run(task)
        if self.memory and self.memory.reasoning is not None:
            real = isinstance(llm, NebiusClient)
            self.last_review = self.memory.reasoning.review(task, res.verified_success, llm if real else None)
        if self.memory:
            self.memory.end_run(task, res.verified_success, [self.robot.spec.name], self.scene)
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
          vision: Optional[str] = None,
          settings: Optional[Settings] = None, task_name: str = "", log: bool = True, quiet: bool = False,
          record: bool = True, require_approval: bool = False, hw_kwargs: Optional[dict] = None,
          memory="auto", reasoning: bool = False, scene: str = "cubes", limits: str = "default") -> Harness:
    """memory: "auto" (saved to runs/memory.json when logs are on), "off", or a file path.
    reasoning: step records, beliefs, lessons and self-review (see yugam/reasoning.py).
    scene: "cubes" (default table) or "sort" (known scene practice: parts into bins, then park).
    limits: "default" or "blupe" (max 20 deg per 100 ms on every joint, see safety/limits.py)."""
    settings = settings or Settings.from_env()
    spec = load_arm(arm)
    safety = make_safety(limits, keep_out=list(keep_out or []), require_approval=require_approval)
    sc = None
    if backend == "sim":
        from .robot.sim_mujoco import MujocoArm, SceneConfig, sort_scene
        if scene == "sort":
            sc = sort_scene(seed, arm)
            sc.keep_out = safety.keep_out
        elif scene == "cubes":
            sc = SceneConfig(seed=seed, keep_out=safety.keep_out)
        else:
            raise ValueError("scene must be cubes or sort for one arm")
        be = MujocoArm(spec, sc, assist_grasp=assist_grasp,
                       chaos_drop=chaos_drop, record_camera="front" if record else None)
    elif backend == "blupe":
        from .robot.blupe import BluPeArm
        be = BluPeArm(spec, **(hw_kwargs or {}))
    elif backend == "so101":
        from .robot.hardware import LeRobotSO101
        be = LeRobotSO101(spec, **(hw_kwargs or {}))
    elif backend == "ros2":
        from .robot.hardware import ROS2Arm
        be = ROS2Arm(spec, **(hw_kwargs or {}))
    else:
        raise ValueError(f"unknown backend {backend} (sim, so101, ros2, blupe)")
    robot = Robot(be, safety)
    runlog = RunLog(settings.runs_dir, task_name, enabled=log, quiet=quiet)
    vision = vision or ("nebius" if use_vlm else "off")
    vlm = make_vision(vision, settings, getattr(be, "ground_truth_objects", None))
    skills = Skills(robot, runlog, vlm)
    policies = default_policies()
    tools = build_tools(skills, policies)
    mem = Memory(_memory_path(memory, settings, log),
                 clock=(lambda: be.world.data.time) if backend == "sim" else None)
    if record and backend == "sim":
        mem.frame_clock = lambda: len(be.world.frames)
    skills.shared_memory = mem
    add_memory_tools(tools, spec.name, mem,
                     lambda: ({spec.name: be.holding()}, {spec.name: robot.state()["tool_pos_m"]}))
    if reasoning:
        from .reasoning import ReasoningMemory, add_reasoning_tools
        rm = ReasoningMemory(mem)
        mem.reasoning = rm
        if log:
            rm.out_dir = runlog.dir / "reasoning"
            rm.out_dir.mkdir(parents=True, exist_ok=True)
        if backend == "sim":
            rm.frame_fn = lambda arm: be.render("front", 320, 240)  # noqa: E731
        rm.state_fn = lambda arm: {k: robot.state()[k]  # noqa: E731
                                   for k in ("joints_deg", "tool_pos_m", "gripper_width_m", "holding")}
        add_reasoning_tools(tools, spec.name, rm)
    if sc is not None and sc.names:
        from .names import NameMap, apply_names
        apply_names(tools, NameMap(sc.names))
        mem.display = NameMap(sc.names).to_agent
    return Harness(robot, skills, tools, runlog, policies, settings, mem, f"{scene} {arm} seed {seed}",
                   default_task=sc.task if sc is not None else "")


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
    vision_label: str = "off"
    planner_label: str = "mock"
    last_result: object = None
    memory: Optional[Memory] = None
    scene: str = ""
    title: str = "Yugam   two arms hand over a cube"
    scene_note: str = ""
    rerun_path: Optional[str] = None
    last_review: Optional[dict] = None
    arm_tasks: dict = field(default_factory=dict)   # per arm task (sort scene), else every arm gets the task
    default_task: str = ""

    def team(self, llms: dict, max_steps: int = 30, max_rounds: int = 80):
        from .team.runner import Team, team_prompt
        members = list(self.robots)
        agents = {n: Agent(llms[n], self.tools[n], self.robots[n], self.log, max_steps, name=n,
                           extra_prompt=team_prompt(n, members, self.robots[n].spec.base_xyz, self.roles.get(n, ""))
                           + ("\n" + self.scene_note if self.scene_note else "")
                           + ("\n" + self.memory.prompt_brief() if self.memory else ""))
                  for n in members}
        return Team(agents, self.bus, self.board, self.log, max_rounds)

    def run(self, task: str, llm: str = "mock", model: Optional[str] = None, max_steps: int = 30):
        llms = make_team_llms(llm, list(self.robots), self.roles, self.settings, model)
        self.planner_label = "offline rule planners" if llm == "mock" else (model or self.settings.planner_model)
        res = self.team(llms, max_steps).run(task, self.arm_tasks or None)
        self.last_result = res
        if self.memory and self.memory.reasoning is not None:
            review_llm = None if llm == "mock" else make_llm(llm, self.settings, model)
            self.last_review = self.memory.reasoning.review(task, res.success, review_llm)
        if self.memory:
            self.memory.end_run(task, res.success, list(self.robots), self.scene)
        self.log.summary(**res.to_dict())
        return res

    def close(self, save_video: bool = True, polished: Optional[bool] = None,
              rerun: bool = False) -> Optional[str]:
        """Save the video (polished demo MP4 if both cameras were recorded, else a GIF) and clean up.
        rerun=True also saves run.rrd for the Rerun viewer (needs: pip install rerun-sdk)."""
        path = None
        w = self.world
        if rerun and self.log.enabled and getattr(w, "frames", None):
            from . import rerun_export
            if rerun_export.available():
                self.rerun_path = rerun_export.export(
                    str(self.log.dir / "run.rrd"), dict(getattr(w, "frames_by_cam", {}) or {"front": w.frames}),
                    self.log.captions, self.memory.timeline if self.memory else None, title=self.title)
            else:
                print('Rerun is not installed, so no run.rrd. Install it with: pip install -e ".[viewer]"')
        if save_video and self.log.enabled and getattr(w, "frames", None):
            if polished is None:
                polished = len(getattr(w, "record_cameras", [])) > 1
            if polished:
                from .video import compose
                r = self.last_result
                ok = None if r is None else r.success
                text = {True: "SUCCESS  (checked by camera)", False: "FAILED", None: "NOT CHECKED"}[ok]
                cams = w.record_cameras
                path = compose(w.frames_by_cam[cams[0]], w.frames_by_cam.get(cams[1]), self.log.captions,
                               str(self.log.dir / "demo"), title=self.title,
                               subtitle=f"planner: {self.planner_label}   vision: {self.vision_label}",
                               arms=list(self.robots), result_text=text, success=ok,
                               memory_track=self.memory.timeline if self.memory else None,
                               memory_title=("Reasoning memory (what the arms remember and learned)"
                                             if self.memory and self.memory.reasoning is not None else None))
            else:
                path = self.log.video(w.frames)
        w.close()
        self.log.close()
        return path


CUBE_TASK = "Hand the red cube from A to B, and B puts it on the blue tray."
CELL_TASK = ("Move the red part from station 1 to station 2: A picks it from the infeed conveyor and hands it "
             "to B, and B loads it into the fixture.")
CELL_NOTE = ("WORK CELL: this is an industrial cell with two stations. Station 1 (arm A) has the infeed "
             "conveyor where parts arrive, and a reject_tray for bad parts. Station 2 (arm B) has the fixture "
             "where parts must be loaded. Parts move between stations only by a handover in the zone between "
             "the white lines. A part counts as done only when the cameras confirm it is in the fixture.")


def make_team_llms(kind: str, members: list[str], roles: dict, settings: Settings,
                   model: Optional[str] = None) -> dict:
    if kind == "mock":
        from .llm.mock_team import MockGiver, MockReceiver
        out = {}
        for n in members:
            partner = next(m for m in members if m != n)
            role = roles.get(n)
            if role == "sorter":
                from .llm.mock import MockPlanner
                out[n] = MockPlanner()
            else:
                out[n] = MockGiver(n, partner) if role == "giver" else MockReceiver(n, partner)
        return out
    return {n: make_llm(kind, settings, model) for n in members}


def build_team(arms=("arm6", "arm6"), names=("A", "B"), *, gap: float = 0.75, seed: int = 0,
               settings: Optional[Settings] = None, task_name: str = "handover", log: bool = True,
               quiet: bool = False, record: bool = True, chaos_drop: float = 0.0,
               roles: Optional[dict] = None, vision: str = "mock", polished: bool = False,
               memory="auto", scene: str = "cubes", reasoning: bool = False,
               limits: str = "default") -> TeamHarness:
    """Two arms facing each other across a table, gap meters apart (base to base).

    vision: "mock" (offline stand in), "nebius" (real vision model) or "off".
    polished: record front and overhead cameras for the side by side demo video.
    memory: "auto" (shared memory saved to runs/memory.json when logs are on), "off", or a file path.
    scene: "cubes" (plain table), "cell" (industrial cell: conveyor, part, fixture; same physics) or
           "sort" (Track 2 known scene: two arms side by side, like a dual YAM station, each sorts its
           parts into bins and parks; gap is then the distance between the two bases).
    limits: "default" or "blupe" (max 20 deg per 100 ms per joint, like the live BluPe stations).
    reasoning: turn on the reasoning memory (step records, beliefs, lessons, self-review). Needs memory."""
    import numpy as np

    from .names import NameMap, apply_names
    from .robot.sim_mujoco import MujocoWorld, bimanual_sort_scene, cell_scene, handover_scene
    from .team.bus import MessageBus, TeamBoard
    from .team.tools import add_team_tools

    if len(arms) != 2 or len(names) != 2:
        raise ValueError("the handover scene has exactly two arms")
    settings = settings or Settings.from_env()
    if scene == "sort":
        gap = 0.6 if gap == 0.75 else gap
        specs = [load_arm(arms[0]).placed((0, -gap / 2, 0), 0.0, names[0]),
                 load_arm(arms[1]).placed((0, gap / 2, 0), 0.0, names[1])]
    else:
        specs = [load_arm(arms[0]).placed((0, 0, 0), 0.0, names[0]),
                 load_arm(arms[1]).placed((gap, 0, 0), np.pi, names[1])]
    prefixes = [f"{n.lower()}_" for n in names]
    rec = (["front", "overhead"] if polished else "front") if record else None
    if scene not in ("cubes", "cell", "sort"):
        raise ValueError("scene must be cubes, cell or sort")
    if scene == "sort":
        sc = bimanual_sort_scene(seed=seed, gap=gap)
        if tuple(names) != ("A", "B"):
            sc.arm_tasks = dict(zip(names, sc.arm_tasks.values()))
    else:
        sc = cell_scene(seed=seed, gap=gap) if scene == "cell" else handover_scene(seed=seed, gap=gap)
    world = MujocoWorld(list(zip(prefixes, specs)), sc,
                        chaos_drop=chaos_drop, record_camera=rec,
                        record_size=(640, 480) if polished else (480, 360))
    runlog = RunLog(settings.runs_dir, task_name, enabled=log, quiet=quiet)
    if record:
        runlog.frame_clock = lambda: len(world.frames)
    vlm = make_vision(vision, settings, world.ground_truth_objects)
    robots = {n: Robot(world.arm(p), make_safety(limits)) for n, p in zip(names, prefixes)}
    for n, rb in robots.items():   # each guard knows where the other arms are
        rb.guard.cfg.other_arms = [o.link_points for m, o in robots.items() if m != n]
    bus = MessageBus(list(names), runlog)
    board = TeamBoard(robots, bus)
    hp = (gap / 2, 0.0, 0.22)
    mem = Memory(_memory_path(memory, settings, log), clock=lambda: world.data.time)
    if record:
        mem.frame_clock = lambda: len(world.frames)
    holding = lambda: ({n: rb.backend.holding() for n, rb in robots.items()},  # noqa: E731
                       {n: rb.state()["tool_pos_m"] for n, rb in robots.items()})
    rm = None
    if reasoning:
        from .reasoning import ReasoningMemory
        rm = ReasoningMemory(mem)
        mem.reasoning = rm
        if log:
            rm.out_dir = runlog.dir / "reasoning"
            rm.out_dir.mkdir(parents=True, exist_ok=True)
        cam = "front"
        rm.frame_fn = lambda arm: world.render(cam, 320, 240)  # noqa: E731
        rm.state_fn = lambda arm: {k: robots[arm].state()[k]  # noqa: E731
                                   for k in ("joints_deg", "tool_pos_m", "gripper_width_m", "holding")}
    skills, tools = {}, {}
    for n, rb in robots.items():
        sk = Skills(rb, runlog, vlm)
        sk.shared_memory = mem
        skills[n] = sk
        tools[n] = add_team_tools(build_tools(sk, default_policies()), n, sk, bus, board, hp)
        add_memory_tools(tools[n], n, mem, holding)
        if rm is not None:
            from .reasoning import add_reasoning_tools
            add_reasoning_tools(tools[n], n, rm)
        if sc.names:
            apply_names(tools[n], NameMap(sc.names))
    if sc.names:
        mem.display = NameMap(sc.names).to_agent
    roles = roles or ({n: "sorter" for n in names} if scene == "sort" else {names[0]: "giver", names[1]: "receiver"})
    return TeamHarness(world, robots, skills, tools, bus, board, runlog, settings, roles, hp,
                       vision_label=getattr(vlm, "label", "off") if vlm else "off", memory=mem,
                       scene=f"{scene} {arms[0]},{arms[1]} seed {seed}", title=sc.title,
                       scene_note=CELL_NOTE if scene == "cell" else "",
                       arm_tasks=dict(sc.arm_tasks or {}), default_task=sc.task or "")


def make_vision(kind: str, settings: Settings, truth_fn=None):
    """The vision model used for second looks and rescue: offline stand in, Nebius (Nemotron),
    Cosmos 3 Reasoner (optional), or none."""
    if kind in (None, "off", "none"):
        return None
    if kind == "mock":
        from .perception.vlm import MockVLM
        return MockVLM(truth_fn)
    if kind == "nebius":
        from .llm.client import NebiusClient
        from .perception.vlm import VLMPerception
        return VLMPerception(NebiusClient(settings, model=settings.vlm_model), settings.vlm_model)
    if kind == "cosmos":
        from .perception.vlm import CosmosVLM
        return CosmosVLM(settings)
    raise ValueError(f"unknown vision '{kind}' (use mock, nebius, cosmos or off)")
