"""MuJoCo simulation backend (one arm or several arms in one scene).

The MJCF model is generated from ArmSpecs, so any preset (arm3..arm7) or
any serial URDF arm gets a working sim with a table, colored cubes, trays,
an overhead RGB-D camera, a front camera and a wrist camera per arm.

    world = MujocoWorld([("a_", spec_a), ("b_", spec_b)], scene)
    arm_a, arm_b = world.arm("a_"), world.arm("b_")   # each is an ArmBackend

MujocoArm(spec, scene) is the one arm shortcut (names have no prefix).

Notes
* Rendering is offscreen. On a headless Linux box set MUJOCO_GL=egl.
* "assist_grasp" (on by default) welds the cube to the gripper once the
  fingers close around it. This keeps demos reliable (and makes handovers
  possible with simple grippers). Turn it off to test pure friction grasps.
* "chaos_drop" makes a held cube slip on the next move with some
  probability. Use it to show that the agent notices failure and retries.
* Arm links collide with objects but not with the table or each other.
  The SafetyGuard keeps arms off the table and away from each other.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402

from ..safety.guard import Box  # noqa: E402
from .base import ArmBackend, CameraFrame  # noqa: E402
from .spec import ArmSpec, _rpy_to_rot  # noqa: E402

COLORS = {
    "red": (0.85, 0.1, 0.1),
    "green": (0.1, 0.7, 0.15),
    "yellow": (0.95, 0.85, 0.1),
    "blue": (0.1, 0.25, 0.9),
    "purple": (0.6, 0.15, 0.75),
    "orange": (1.0, 0.5, 0.05),
}


@dataclass
class ObjectSpec:
    name: str
    color: str
    half: float = 0.02  # cube half size
    pos: Optional[tuple[float, float]] = None


@dataclass
class TraySpec:
    name: str
    color: str
    pos: tuple[float, float]
    half: float = 0.05


@dataclass
class CameraSpec:
    name: str
    pos: tuple[float, float, float]
    xyaxes: tuple[float, ...]
    fovy: float = 50.0


@dataclass
class SceneConfig:
    objects: list[ObjectSpec] = field(default_factory=lambda: [
        ObjectSpec("red_cube", "red"), ObjectSpec("green_cube", "green"), ObjectSpec("yellow_cube", "yellow")])
    trays: list[TraySpec] = field(default_factory=lambda: [
        TraySpec("blue_tray", "blue", (0.24, 0.27)), TraySpec("purple_tray", "purple", (0.24, -0.27))])
    object_region: tuple[tuple[float, float], tuple[float, float]] = ((0.27, 0.47), (-0.17, 0.17))
    keep_out: list[Box] = field(default_factory=list)
    table_center: tuple[float, float] = (0.25, 0.0)
    table_half: tuple[float, float] = (0.55, 0.6)
    cameras: list[CameraSpec] = field(default_factory=lambda: [
        CameraSpec("overhead", (0.3, 0, 1.05), (0, -1, 0, 1, 0, 0), 50),
        CameraSpec("front", (1.15, 0.0, 0.65), (0, 1, 0, -0.45, 0, 0.89), 50),
        CameraSpec("side", (0.3, -1.0, 0.55), (1, 0, 0, 0, 0.45, 0.89), 55)])
    seed: int = 0
    decor: list[str] = field(default_factory=list)   # extra look-only geoms (no collision), XML lines
    table_rgba: Optional[str] = None                  # plain table color instead of the checker
    names: dict = field(default_factory=dict)         # sim name -> name the agents see, e.g. red_cube -> red_part
    title: str = "Yugam   two arms hand over a cube"
    arm_tasks: dict = field(default_factory=dict)     # arm name -> its own task (bimanual sorting)
    task: str = ""                                    # default task text for this scene


def handover_scene(seed: int = 0, gap: float = 0.75) -> SceneConfig:
    """Two arms facing each other: arm A at x=0, arm B at x=gap (turned 180 deg).
    Cubes start near arm A; the blue tray is only reachable by arm B."""
    mid = gap / 2
    return SceneConfig(
        objects=[ObjectSpec("red_cube", "red"), ObjectSpec("green_cube", "green")],
        trays=[TraySpec("blue_tray", "blue", (gap - 0.22, 0.24)), TraySpec("purple_tray", "purple", (0.22, -0.26))],
        object_region=((0.2, 0.3), (-0.12, 0.14)),
        table_center=(mid, 0.0), table_half=(mid + 0.3, 0.6),
        cameras=[CameraSpec("overhead", (mid, 0, 1.25), (0, -1, 0, 1, 0, 0), 55),
                 CameraSpec("front", (mid, -1.25, 0.7), (1, 0, 0, 0, 0.45, 0.89), 50),
                 CameraSpec("side", (mid + 1.2, 0.9, 0.7), (-0.6, 0.8, 0, -0.35, -0.26, 0.9), 50)],
        seed=seed)


def _vbox(name, pos, size, rgba) -> str:
    """A box you can see but not touch (no collision). Grey and white only, so the color detector ignores it."""
    return (f'    <geom name="{name}" type="box" pos="{_fmt(pos)}" size="{_fmt(size)}" rgba="{rgba}" '
            f'contype="0" conaffinity="0"/>')


def _vcyl(name, pos, r, half, rgba, axis="0 1 0") -> str:
    return (f'    <geom name="{name}" type="cylinder" pos="{_fmt(pos)}" size="{r} {half}" zaxis="{axis}" '
            f'rgba="{rgba}" contype="0" conaffinity="0"/>')


CELL_NAMES = {"red_cube": "red_part", "green_cube": "green_part",
              "blue_tray": "fixture", "purple_tray": "reject_tray"}


SORT_COLORS = {"red": "blue", "yellow": "blue", "green": "purple", "orange": "purple"}   # part -> bin


def _sort_names(parts) -> dict:
    n = {f"{c}_cube": f"{c}_part" for c in parts}
    n.update({"blue_tray": "blue_bin", "purple_tray": "purple_bin"})
    return n


def _sort_task(parts) -> str:
    jobs = [f"the {c} part in the {SORT_COLORS[c]} bin" for c in parts]
    return "Sort the parts: put " + ", ".join(jobs[:-1]) + (" and " if len(jobs) > 1 else "") + jobs[-1] + \
        ", then park the arm."


def sort_scene(seed: int = 0, arm: str = "so101") -> SceneConfig:
    """Known scene practice: one arm sorts loose parts into two bins, then parks.
    The SO-101 preset reaches little with the gripper pointing down, so its parts sit close."""
    rng = np.random.default_rng(seed + 100)
    j = lambda: rng.uniform(-0.008, 0.008)  # noqa: E731
    if arm == "so101":
        parts = ["red", "green", "yellow"]
        pos = [(0.195 + j() / 2, -0.045 + j() / 2), (0.195 + j() / 2, 0.045 + j() / 2), (0.17 + j() / 2, 0.0 + j() / 2)]
        trays = [TraySpec("blue_tray", "blue", (0.135, 0.125), 0.04), TraySpec("purple_tray", "purple", (0.135, -0.125), 0.04)]
        objs = [ObjectSpec(f"{c}_cube", c, 0.016, p) for c, p in zip(parts, pos)]
        cams = [CameraSpec("overhead", (0.15, 0, 0.7), (0, -1, 0, 1, 0, 0), 50),
                CameraSpec("front", (0.75, 0.0, 0.45), (0, 1, 0, -0.45, 0, 0.89), 45),
                CameraSpec("side", (0.15, -0.6, 0.35), (1, 0, 0, 0, 0.45, 0.89), 55)]
        tc, th = (0.15, 0.0), (0.3, 0.35)
    else:
        parts = ["red", "green", "yellow", "orange"]
        pos = [(0.33 + j(), -0.12 + j()), (0.45 + j(), -0.04 + j()), (0.33 + j(), 0.05 + j()), (0.45 + j(), 0.13 + j())]
        trays = [TraySpec("blue_tray", "blue", (0.22, 0.28)), TraySpec("purple_tray", "purple", (0.22, -0.28))]
        objs = [ObjectSpec(f"{c}_cube", c, 0.02, p) for c, p in zip(parts, pos)]
        cams = SceneConfig().cameras
        tc, th = (0.25, 0.0), (0.55, 0.6)
    return SceneConfig(objects=objs, trays=trays, cameras=cams, table_center=tc, table_half=th, seed=seed,
                       table_rgba="0.42 0.44 0.47 1", names=_sort_names(parts), task=_sort_task(parts),
                       title="Yugam   known scene: sort parts into bins")


def bimanual_sort_scene(seed: int = 0, gap: float = 0.6) -> SceneConfig:
    """Two arms side by side, both facing +x (like a dual YAM station): A at y=-gap/2, B at y=+gap/2.
    Each arm sorts the parts on its own side into its own bin, then parks."""
    rng = np.random.default_rng(seed + 200)
    j = lambda: rng.uniform(-0.01, 0.01)  # noqa: E731
    h = gap / 2
    a_parts, b_parts = ["red", "yellow"], ["green", "orange"]
    pos = {"red": (0.3 + j(), -h + 0.1 + j()), "yellow": (0.4 + j(), -h + 0.17 + j()),
           "green": (0.3 + j(), h - 0.1 + j()), "orange": (0.4 + j(), h - 0.17 + j())}
    objs = [ObjectSpec(f"{c}_cube", c, 0.02, pos[c]) for c in a_parts + b_parts]
    trays = [TraySpec("blue_tray", "blue", (0.24, -h - 0.22)), TraySpec("purple_tray", "purple", (0.24, h + 0.22))]
    cams = [CameraSpec("overhead", (0.3, 0, 1.35), (0, -1, 0, 1, 0, 0), 60),
            CameraSpec("front", (1.35, 0.0, 0.8), (0, 1, 0, -0.45, 0, 0.89), 55),
            CameraSpec("side", (0.3, -1.3, 0.7), (1, 0, 0, 0, 0.45, 0.89), 60)]
    names = _sort_names(a_parts + b_parts)
    return SceneConfig(objects=objs, trays=trays, cameras=cams, table_center=(0.25, 0.0),
                       table_half=(0.55, h + 0.45), seed=seed, table_rgba="0.42 0.44 0.47 1", names=names,
                       arm_tasks={"A": _sort_task(a_parts), "B": _sort_task(b_parts)},
                       task="Sort the parts into the bins: each arm sorts the parts on its side, then parks.",
                       title="Yugam   known scene: two arms sort parts into bins")


def cell_scene(seed: int = 0, gap: float = 0.75) -> SceneConfig:
    """Industrial cell: station 1 (arm A) takes parts off an infeed conveyor, hands them to
    station 2 (arm B), which loads them into a fixture. Same physics as handover_scene, so it is
    just as reliable; only the look and the names change."""
    sc = handover_scene(seed, gap)
    sc.trays[1].pos = (0.22, -0.31)     # reject tray just past the end of the conveyor
    mid = gap / 2
    fx, fy = sc.trays[0].pos            # fixture (blue tray) at station 2
    rx, ry = sc.trays[1].pos            # reject tray (purple) at station 1
    steel, dark, belt, white, roller = "0.55 0.57 0.6 1", "0.2 0.21 0.23 1", "0.13 0.13 0.14 1", \
        "0.92 0.92 0.92 1", "0.7 0.72 0.75 1"
    d = []
    # infeed conveyor under the parts at station 1 (runs along y)
    d.append(_vbox("conveyor_belt", (0.25, 0.06, 0.0006), (0.075, 0.25, 0.0006), belt))
    for i, y in enumerate((-0.19, 0.31)):
        d.append(_vcyl(f"conveyor_roller{i}", (0.25, y, 0.0), 0.012, 0.08, roller, "1 0 0"))
    for i, x in enumerate((0.168, 0.332)):
        d.append(_vbox(f"conveyor_rail{i}", (x, 0.06, 0.008), (0.006, 0.26, 0.008), steel))
    # fixture walls around the blue nest at station 2
    h = sc.trays[0].half + 0.012
    for i, (dx, dy, sx, sy) in enumerate(((h, 0, 0.006, h), (-h, 0, 0.006, h), (0, h, h, 0.006), (0, -h, h, 0.006))):
        d.append(_vbox(f"fixture_wall{i}", (fx + dx, fy + dy, 0.009), (sx, sy, 0.009), dark))
    d.append(_vbox("fixture_plate", (fx, fy, 0.0005), (h + 0.02, h + 0.02, 0.0005), steel))
    # reject tray rim at station 1
    hr = sc.trays[1].half + 0.008
    d.append(_vbox("reject_plate", (rx, ry, 0.0005), (hr + 0.01, hr + 0.01, 0.0005), dark))
    # white floor lines marking the two stations and the handover zone between them
    for i, x in enumerate((mid - 0.07, mid + 0.07)):
        d.append(_vbox(f"zone_line{i}", (x, 0.0, 0.0004), (0.003, 0.45, 0.0004), white))
    for i, (x, w) in enumerate(((-0.13, 0.0035), (gap + 0.13, 0.0035))):
        d.append(_vbox(f"station_edge{i}", (x, 0.0, 0.0004), (w, 0.45, 0.0004), white))
    sc.decor = d
    sc.table_rgba = "0.42 0.44 0.47 1"
    sc.names = dict(CELL_NAMES)
    sc.title = "Yugam   industrial cell: part transfer"
    return sc


def _quat_from_R(R) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).flatten())
    return q


def _fmt(v) -> str:
    return " ".join(f"{x:.6g}" for x in v)


def _arm_xml(p: str, spec: ArmSpec) -> list[str]:
    """Nested body XML for one arm. p is the name prefix ('' or 'a_')."""
    r = spec.link_radius
    g = spec.gripper
    body_xml = []
    ind0 = "    "
    T_base = spec.base_T()
    base_h = spec.joints[0].origin_xyz[2]
    bpos = T_base[:3, 3] + np.array([0, 0, base_h / 2])
    body_xml.append(f'    <geom name="{p}pedestal" type="cylinder" pos="{_fmt(bpos)}" size="0.05 {base_h / 2:.4f}" '
                    f'rgba="0.3 0.3 0.35 1" contype="0" conaffinity="0"/>')
    depth = 0
    for i, j in enumerate(spec.joints):
        T0 = np.eye(4)
        T0[:3, :3] = _rpy_to_rot(j.origin_rpy)
        T0[:3, 3] = j.origin_xyz
        if i == 0:
            T0 = T_base @ T0
        quat = _quat_from_R(T0[:3, :3])
        ax = np.array(j.axis) / np.linalg.norm(j.axis)
        nxt = spec.joints[i + 1].origin_xyz if i + 1 < spec.dof else None
        ind = ind0 * (depth + 1)
        body_xml.append(ind + f'<body name="{p}link{i}" pos="{_fmt(T0[:3, 3])}" quat="{_fmt(quat)}" gravcomp="1">')
        body_xml.append(ind + f'  <joint name="{p}{j.name}" axis="{_fmt(ax)}" range="{j.lower:.5f} {j.upper:.5f}" '
                              f'damping="2" armature="0.02"/>')
        if nxt is not None and np.linalg.norm(nxt) > 1e-6:
            body_xml.append(ind + f'  <geom type="capsule" size="{r * (0.95 ** i):.4f}" fromto="0 0 0 {_fmt(nxt)}" '
                                  f'rgba="0.82 0.82 0.85 1" mass="{0.4 * 0.85 ** i:.3f}" contype="2" conaffinity="0"/>')
        else:
            body_xml.append(ind + f'  <geom type="sphere" size="{r * 0.9:.4f}" rgba="0.82 0.82 0.85 1" mass="0.1" '
                                  f'contype="2" conaffinity="0"/>')
        depth += 1

    ind = ind0 * (depth + 1)
    tq = _quat_from_R(_rpy_to_rot(spec.tool_rpy))
    tool_xyz = np.array(spec.tool_xyz)
    fl = g.finger_length if g else 0.0
    palm_z = -fl - 0.012
    palm_local = tool_xyz + _rpy_to_rot(spec.tool_rpy) @ np.array([0, 0, palm_z])
    if np.linalg.norm(palm_local) > 0.01:
        body_xml.append(ind + f'<geom type="capsule" size="{r * 0.7:.4f}" fromto="0 0 0 {_fmt(palm_local)}" '
                              f'rgba="0.82 0.82 0.85 1" mass="0.1" contype="2" conaffinity="0"/>')
    body_xml.append(ind + f'<body name="{p}tool" pos="{_fmt(tool_xyz)}" quat="{_fmt(tq)}" gravcomp="1">')
    t = ind + ind0
    body_xml.append(t + f'<site name="{p}tcp" size="0.006" rgba="1 0 1 0.6"/>')
    body_xml.append(t + f'<camera name="{p}wrist" pos="0 -0.045 {palm_z - 0.01:.4f}" xyaxes="1 0 0 0 -1 0" fovy="70"/>')
    if g:
        body_xml.append(t + f'<geom name="{p}palm" type="box" size="0.018 {g.max_width / 2 + 0.012:.4f} 0.012" '
                            f'pos="0 0 {palm_z:.4f}" rgba="0.25 0.25 0.28 1" mass="0.1" contype="2" conaffinity="0"/>')
        for side, sgn in (("left", 1), ("right", -1)):
            body_xml.append(t + f'<body name="{p}finger_{side}" pos="0 0 {-fl / 2:.4f}" gravcomp="1">')
            body_xml.append(t + ind0 + f'<joint name="{p}finger_{side}" type="slide" axis="0 {sgn} 0" '
                                       f'range="0 {g.max_width / 2:.4f}" damping="5" armature="0.01"/>')
            body_xml.append(t + ind0 + f'<geom name="{p}finger_{side}" type="box" size="0.012 0.006 {fl / 2:.4f}" '
                                       f'pos="0 {sgn * 0.006:.4f} 0" rgba="0.2 0.2 0.22 1" mass="0.03" '
                                       f'friction="2 0.05 0.001" condim="4" contype="2" conaffinity="0"/>')
            body_xml.append(t + '</body>')
    body_xml.append(ind + '</body>')
    for d in range(depth, 0, -1):
        body_xml.append(ind0 * d + '</body>')
    return body_xml


def build_mjcf(arms: list[tuple[str, ArmSpec]], scene: SceneConfig, rng: np.random.Generator) -> tuple[str, dict]:
    """Returns (xml, object start positions)."""
    body_xml: list[str] = []
    for p, spec in arms:
        body_xml += _arm_xml(p, spec)

    placed: dict[str, np.ndarray] = {}
    tray_xy = [np.array(tr.pos) for tr in scene.trays]
    (x0, x1), (y0, y1) = scene.object_region
    obj_xml = []
    for o in scene.objects:
        if o.pos is not None:
            pxy = np.array(o.pos)
        else:
            for _ in range(500):
                pxy = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
                if all(np.linalg.norm(pxy - q) > 0.09 for q in placed.values()) and \
                        all(np.linalg.norm(pxy - q) > 0.11 for q in tray_xy):
                    break
        placed[o.name] = pxy
        yaw = rng.uniform(-0.6, 0.6)
        obj_xml.append(f'    <body name="{o.name}" pos="{pxy[0]:.4f} {pxy[1]:.4f} {o.half + 0.001:.4f}" '
                       f'euler="0 0 {yaw:.3f}">\n      <freejoint name="{o.name}"/>\n'
                       f'      <geom name="{o.name}" type="box" size="{o.half} {o.half} {o.half}" '
                       f'rgba="{_fmt(COLORS[o.color])} 1" mass="0.05" friction="1.5 0.05 0.001" condim="4" '
                       f'contype="1" conaffinity="3"/>\n    </body>')
    tray_xml = [f'    <geom name="{tr.name}" type="box" pos="{tr.pos[0]} {tr.pos[1]} 0.002" '
                f'size="{tr.half} {tr.half} 0.002" rgba="{_fmt(COLORS[tr.color])} 1"/>' for tr in scene.trays]
    zone_xml = []
    for z in scene.keep_out:
        c = (np.array(z.lo) + np.array(z.hi)) / 2
        h = (np.array(z.hi) - np.array(z.lo)) / 2
        zone_xml.append(f'    <geom name="zone_{z.name}" type="box" pos="{_fmt(c)}" size="{_fmt(h)}" '
                        f'rgba="1 0 0 0.15" contype="0" conaffinity="0"/>')
    cam_xml = [f'    <camera name="{c.name}" pos="{_fmt(c.pos)}" xyaxes="{_fmt(c.xyaxes)}" fovy="{c.fovy}"/>'
               for c in scene.cameras]

    acts, welds = [], []
    for p, spec in arms:
        for j in spec.joints:
            acts.append(f'    <position name="{p}act_{j.name}" joint="{p}{j.name}" kp="300" kv="25" '
                        f'ctrlrange="{j.lower:.5f} {j.upper:.5f}"/>')
        if spec.gripper:
            for side in ("left", "right"):
                acts.append(f'    <position name="{p}act_finger_{side}" joint="{p}finger_{side}" kp="60" kv="4" '
                            f'ctrlrange="0 {spec.gripper.max_width / 2:.4f}" forcerange="-15 15"/>')
            for o in scene.objects:
                welds.append(f'    <weld name="{p}grasp_{o.name}" body1="{p}tool" body2="{o.name}" active="false" '
                             f'solref="0.01 1"/>')

    tc, th = scene.table_center, scene.table_half
    table_look = f'rgba="{scene.table_rgba}"' if scene.table_rgba else 'material="table"'
    nl = "\n"
    xml = f"""<mujoco model="yugam">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual>
    <global offwidth="1280" offheight="960"/>
    <quality shadowsize="2048"/>
    <headlight ambient="0.25 0.25 0.25" diffuse="0.25 0.25 0.25" specular="0 0 0"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.32 0.36 0.44" rgb2="0.06 0.07 0.09" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.62 0.58 0.52" rgb2="0.58 0.54 0.48" width="256" height="256"/>
    <material name="table" texture="grid" texrepeat="6 6" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="0.3 0 1.6" dir="0.2 0.1 -1" directional="true" diffuse="0.45 0.45 0.45" specular="0.1 0.1 0.1"/>
    <geom name="floor" type="plane" size="3 3 0.1" pos="0 0 -0.75" rgba="0.3 0.3 0.32 1"/>
    <geom name="table" type="box" pos="{tc[0]} {tc[1]} -0.02" size="{th[0]} {th[1]} 0.02" {table_look}/>
{nl.join(scene.decor)}
{nl.join(cam_xml)}
{nl.join(tray_xml)}
{nl.join(zone_xml)}
{nl.join(body_xml)}
{nl.join(obj_xml)}
  </worldbody>
  <actuator>
{nl.join(acts)}
  </actuator>
  <equality>
{nl.join(welds)}
  </equality>
</mujoco>"""
    return xml, placed


class MujocoWorld:
    """Shared MuJoCo model + data for one or more arms."""

    def __init__(self, arms: list[tuple[str, ArmSpec]], scene: Optional[SceneConfig] = None, *,
                 assist_grasp: bool = True, chaos_drop: float = 0.0, cam_size=(640, 480),
                 record_camera: Optional[str] = "front", record_every: float = 0.08, record_size=(480, 360)):
        self.scene = scene or SceneConfig()
        self.rng = np.random.default_rng(self.scene.seed)
        self.xml, self.start_xy = build_mjcf(arms, self.scene, self.rng)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.assist_grasp = assist_grasp
        self.chaos_drop = chaos_drop
        self.chaos_drops_left = 1   # one slip per run is enough to show a recovery
        self.cam_size = cam_size
        self._renderers: dict = {}
        self.frames: list[np.ndarray] = []
        cams = [record_camera] if isinstance(record_camera, str) else list(record_camera or [])
        self.record_cameras = cams
        self.frames_by_cam: dict[str, list[np.ndarray]] = {c: [] for c in cams}
        record_camera = cams[0] if cams else None
        self.record_camera = record_camera
        self.record_every = record_every
        self.record_size = record_size
        self._since_frame = 1e9
        self.obj_names = [o.name for o in self.scene.objects]
        self.arms: dict[str, "MujocoArm"] = {}
        for p, spec in arms:
            self.arms[p] = MujocoArm(spec, world=self, prefix=p)
        self.reset()

    def arm(self, prefix: str) -> "MujocoArm":
        return self.arms[prefix]

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.eq_active[:] = 0
        for a in self.arms.values():
            a._reset_pose()
        mujoco.mj_forward(self.model, self.data)
        self.step(0.3, record=False)
        self.chaos_drops_left = 1
        self.frames = []
        self.frames_by_cam = {c: [] for c in self.record_cameras}

    def step(self, seconds: float, record: bool = True):
        n = max(int(round(seconds / self.model.opt.timestep)), 1)
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
            if record and self.record_camera:
                self._since_frame += self.model.opt.timestep
                if self._since_frame >= self.record_every:
                    self._since_frame = 0.0
                    w, h = self.record_size
                    for i, c in enumerate(self.record_cameras):
                        img = self.render(c, w, h)
                        self.frames_by_cam[c].append(img)
                        if i == 0:
                            self.frames.append(img)

    # ------------------------------------------------------------ cameras
    def _renderer(self, w, h, depth=False):
        key = (w, h, depth)
        if key not in self._renderers:
            r = mujoco.Renderer(self.model, h, w)
            if depth:
                r.enable_depth_rendering()
            self._renderers[key] = r
        return self._renderers[key]

    def render(self, cam: str, w: int = 640, h: int = 480) -> np.ndarray:
        r = self._renderer(w, h)
        r.update_scene(self.data, camera=cam)
        return r.render().copy()

    def read_camera(self, name: str) -> CameraFrame:
        w, h = self.cam_size
        rgb = self.render(name, w, h)
        rd = self._renderer(w, h, depth=True)
        rd.update_scene(self.data, camera=name)
        depth = rd.render().astype(np.float32).copy()
        cid = self.model.camera(name).id
        fovy = math.radians(self.model.cam_fovy[cid])
        f = 0.5 * h / math.tan(fovy / 2)
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        T = np.eye(4)
        # MuJoCo camera: x right, y up, looks along -z. Convert to OpenCV (y down, z forward).
        T[:3, :3] = self.data.cam_xmat[cid].reshape(3, 3) @ np.diag([1, -1, -1])
        T[:3, 3] = self.data.cam_xpos[cid]
        return CameraFrame(name, rgb, depth, K, T)

    def ground_truth_objects(self) -> dict:
        out = {n: self.data.xpos[self.model.body(n).id].copy() for n in self.obj_names}
        for tr in self.scene.trays:
            out[tr.name] = np.array([tr.pos[0], tr.pos[1], 0.004])
        return out

    def close(self):
        for r in self._renderers.values():
            try:
                r.close()
            except Exception:
                pass
        self._renderers = {}


class MujocoArm(ArmBackend):
    """One arm inside a MujocoWorld. MujocoArm(spec, scene) makes a one arm world for you."""

    def __init__(self, spec: ArmSpec, scene: Optional[SceneConfig] = None, *, world: Optional[MujocoWorld] = None,
                 prefix: str = "", **world_kwargs):
        self.spec = spec
        self.prefix = prefix
        if world is None:  # one arm shortcut: build our own world and adopt its arm
            world = MujocoWorld([(prefix, spec)], scene, **world_kwargs)
            self.__dict__.update(world.arms[prefix].__dict__)
            world.arms[prefix] = self
            return
        self.world = world
        m = world.model
        p = prefix
        self.jids = [m.joint(p + j.name).id for j in spec.joints]
        self.qadr = [m.jnt_qposadr[i] for i in self.jids]
        self.aids = [m.actuator(f"{p}act_{j.name}").id for j in spec.joints]
        self.has_gripper = spec.gripper is not None
        if self.has_gripper:
            self.finger_q = [m.jnt_qposadr[m.joint(f"{p}finger_{s}").id] for s in ("left", "right")]
            self.finger_a = [m.actuator(f"{p}act_finger_{s}").id for s in ("left", "right")]
            self.weld_ids = {o: m.equality(f"{p}grasp_{o}").id for o in world.obj_names}
        else:
            self.weld_ids = {}
        self.tool_bid = m.body(f"{p}tool").id
        self._held: Optional[str] = None
        self._drop_pending = False
        self.firm_grip = False      # set by pick / receive with grip="firm"
        self.sim_time_moving = 0.0


    # passthroughs
    @property
    def model(self):
        return self.world.model

    @property
    def data(self):
        return self.world.data

    @property
    def frames(self):
        return self.world.frames

    @property
    def scene(self):
        return self.world.scene

    def reset(self):
        self.world.reset()

    def _reset_pose(self):
        d = self.world.data
        q = self.spec.home_q()
        for a, qi, aid in zip(self.qadr, q, self.aids):
            d.qpos[a] = qi
            d.ctrl[aid] = qi
        if self.has_gripper:
            w = self.spec.gripper.max_width / 2
            for a, aid in zip(self.finger_q, self.finger_a):
                d.qpos[a] = w
                d.ctrl[aid] = w
        self._held = None

    def get_joints(self) -> np.ndarray:
        return np.array([self.world.data.qpos[a] for a in self.qadr])

    def follow_joint_path(self, path: np.ndarray, dt: float) -> None:
        d = self.world.data
        for k, q in enumerate(path):
            for aid, qi in zip(self.aids, q):
                d.ctrl[aid] = qi
            self.world.step(dt)
            self.sim_time_moving += dt
            if self._drop_pending and self._held and k > len(path) // 3 and self._over_open_table():
                self._release_weld(force=True)  # the cube slips out
                for aid in self.finger_a:          # fingers spring open so it really falls
                    d.ctrl[aid] = self.spec.gripper.max_width / 2
                self._drop_pending = False
                self.world.chaos_drops_left -= 1
        self.world.step(0.25)  # settle

    # ------------------------------------------------------------ gripper
    def gripper_width(self) -> float:
        if not self.has_gripper:
            return 0.0
        return float(sum(self.world.data.qpos[a] for a in self.finger_q))

    def set_gripper(self, width: float) -> float:
        if not self.has_gripper:
            return 0.0
        g = self.spec.gripper
        half = float(np.clip(width, g.min_width, g.max_width)) / 2
        closing = half * 2 < self.gripper_width() - 1e-3
        if not closing:
            self._release_weld(force=True)
        for aid in self.finger_a:
            self.world.data.ctrl[aid] = half
        self.world.step(0.6)
        if closing:
            self._maybe_attach()
        return self.gripper_width()

    def _object_in_tool(self, name) -> np.ndarray:
        d = self.world.data
        Tt = d.xmat[self.tool_bid].reshape(3, 3)
        bid = self.world.model.body(name).id
        return Tt.T @ (d.xpos[bid] - d.xpos[self.tool_bid])

    def _over_open_table(self) -> bool:
        """Only let a cube slip where it lands on the table, in easy reach (not on the arm itself)."""
        base = self.spec.base_T()[:3, 3]
        tool = self.world.data.xpos[self.tool_bid]
        return float(np.linalg.norm((tool - base)[:2])) > 0.2

    def _maybe_attach(self):
        w = self.gripper_width()
        for name in self.world.obj_names:
            p = self._object_in_tool(name)
            half = next(o.half for o in self.world.scene.objects if o.name == name)
            between = abs(p[0]) < half + 0.012 and abs(p[1]) < w / 2 + 0.01 and abs(p[2]) < half + 0.025
            if between and w > half:  # fingers stopped on the cube
                self._held = name
                if self.world.assist_grasp:
                    self._attach_weld(name)
                # --chaos: the grasp may slip on the next move. A firm grip (grip="firm") squeezes
                # harder, which in the sim stops this injected slip. On real hardware: more grip force.
                if (self.world.chaos_drop > 0 and self.world.chaos_drops_left > 0 and not self.firm_grip
                        and self.world.rng.random() < self.world.chaos_drop):
                    self._drop_pending = True
                return
        self._held = None

    def _attach_weld(self, name):
        m, d = self.world.model, self.world.data
        eid = self.weld_ids[name]
        bid = m.body(name).id
        Rt = d.xmat[self.tool_bid].reshape(3, 3)
        Ro = d.xmat[bid].reshape(3, 3)
        # weld eq_data: anchor(3), relpose pos(3), relpose quat(4), torquescale(1)
        m.eq_data[eid][0:3] = 0.0
        m.eq_data[eid][3:6] = Rt.T @ (d.xpos[bid] - d.xpos[self.tool_bid])
        m.eq_data[eid][6:10] = _quat_from_R(Rt.T @ Ro)
        m.eq_data[eid][10] = 1.0
        d.eq_active[eid] = 1

    def _release_weld(self, force: bool = False):
        for eid in self.weld_ids.values():
            self.world.data.eq_active[eid] = 0
        if force:
            self._held = None

    def holding(self) -> Optional[str]:
        if not self._held:
            return None
        if np.linalg.norm(self._object_in_tool(self._held)) > 0.06:
            self._held = None
        return self._held

    # ------------------------------------------------------------ cameras
    def camera_names(self) -> list[str]:
        return [c.name for c in self.world.scene.cameras] + ["wrist"]

    def render(self, cam: str, w: int = 640, h: int = 480) -> np.ndarray:
        return self.world.render(cam, w, h)

    def read_camera(self, name: str) -> CameraFrame:
        frame = self.world.read_camera(f"{self.prefix}wrist" if name == "wrist" else name)
        frame.name = name
        return frame

    def ground_truth_objects(self) -> dict:
        return self.world.ground_truth_objects()

    def close(self):
        self.world.close()
