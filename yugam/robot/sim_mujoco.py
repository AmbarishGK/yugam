"""MuJoCo simulation backend.

The MJCF model is generated from the ArmSpec, so any preset (arm3..arm7) or
any serial URDF arm gets a working sim with a table, colored cubes, trays,
an overhead RGB-D camera, a front camera and a wrist camera.

Notes
* Rendering is offscreen. On a headless Linux box set MUJOCO_GL=egl.
* "assist_grasp" (on by default) welds the cube to the gripper once the
  fingers close around it. This keeps demos reliable. Turn it off to test
  pure friction grasps.
* "chaos_drop" makes a held cube slip on the next move with some
  probability. Use it to show that the agent notices failure and retries.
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
class SceneConfig:
    objects: list[ObjectSpec] = field(default_factory=lambda: [
        ObjectSpec("red_cube", "red"), ObjectSpec("green_cube", "green"), ObjectSpec("yellow_cube", "yellow")])
    trays: list[TraySpec] = field(default_factory=lambda: [
        TraySpec("blue_tray", "blue", (0.24, 0.27)), TraySpec("purple_tray", "purple", (0.24, -0.27))])
    object_region: tuple[tuple[float, float], tuple[float, float]] = ((0.27, 0.47), (-0.17, 0.17))
    keep_out: list[Box] = field(default_factory=list)
    seed: int = 0


def _quat_from_R(R) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).flatten())
    return q


def _fmt(v) -> str:
    return " ".join(f"{x:.6g}" for x in v)


def build_mjcf(spec: ArmSpec, scene: SceneConfig, rng: np.random.Generator) -> tuple[str, dict]:
    """Returns (xml, object start positions)."""
    r = spec.link_radius
    g = spec.gripper
    body_xml = []
    indent = "    "

    def open_body(i, j):
        pos = np.array(j.origin_xyz) + (np.array(spec.base_xyz) if i == 0 else 0)
        quat = _quat_from_R(_rpy_to_rot(j.origin_rpy))
        ax = np.array(j.axis) / np.linalg.norm(j.axis)
        nxt = spec.joints[i + 1].origin_xyz if i + 1 < spec.dof else None
        lines = [f'<body name="link{i}" pos="{_fmt(pos)}" quat="{_fmt(quat)}" gravcomp="1">',
                 f'  <joint name="{j.name}" axis="{_fmt(ax)}" range="{j.lower:.5f} {j.upper:.5f}" damping="2" armature="0.02"/>']
        if nxt is not None and np.linalg.norm(nxt) > 1e-6:
            lines.append(f'  <geom type="capsule" size="{r * (0.95 ** i):.4f}" fromto="0 0 0 {_fmt(nxt)}" '
                         f'rgba="0.82 0.82 0.85 1" mass="{0.4 * 0.85 ** i:.3f}" contype="2" conaffinity="0"/>')
        else:
            lines.append(f'  <geom type="sphere" size="{r * 0.9:.4f}" rgba="0.82 0.82 0.85 1" mass="0.1" contype="2" conaffinity="0"/>')
        return lines

    depth = 0
    for i, j in enumerate(spec.joints):
        for ln in open_body(i, j):
            body_xml.append(indent * (depth + 2) + ln)
        depth += 1

    # tool / gripper
    tq = _quat_from_R(_rpy_to_rot(spec.tool_rpy))
    tool_xyz = np.array(spec.tool_xyz)
    ind = indent * (depth + 2)
    # forearm or wrist stub from last joint to the palm
    fl = g.finger_length if g else 0.0
    palm_z = -fl - 0.012
    palm_world = tool_xyz + _rpy_to_rot(spec.tool_rpy) @ np.array([0, 0, palm_z])
    if np.linalg.norm(palm_world) > 0.01:
        body_xml.append(ind + f'<geom type="capsule" size="{r * 0.7:.4f}" fromto="0 0 0 {_fmt(palm_world)}" '
                              f'rgba="0.82 0.82 0.85 1" mass="0.1" contype="2" conaffinity="0"/>')
    body_xml.append(ind + f'<body name="tool" pos="{_fmt(tool_xyz)}" quat="{_fmt(tq)}" gravcomp="1">')
    t = ind + indent
    body_xml.append(t + '<site name="tcp" size="0.006" rgba="1 0 1 0.6"/>')
    body_xml.append(t + '<camera name="wrist" pos="0 -0.045 %.4f" xyaxes="1 0 0 0 -1 0" fovy="70"/>' % (palm_z - 0.01))
    if g:
        body_xml.append(t + f'<geom name="palm" type="box" size="0.018 {g.max_width / 2 + 0.012:.4f} 0.012" '
                            f'pos="0 0 {palm_z:.4f}" rgba="0.25 0.25 0.28 1" mass="0.1" contype="2" conaffinity="0"/>')
        for side, sgn in (("left", 1), ("right", -1)):
            body_xml.append(t + f'<body name="finger_{side}" pos="0 0 {-fl / 2:.4f}" gravcomp="1">')
            body_xml.append(t + indent + f'<joint name="finger_{side}" type="slide" axis="0 {sgn} 0" '
                                         f'range="0 {g.max_width / 2:.4f}" damping="5" armature="0.01"/>')
            body_xml.append(t + indent + f'<geom name="finger_{side}" type="box" size="0.012 0.006 {fl / 2:.4f}" '
                                         f'pos="0 {sgn * 0.006:.4f} 0" rgba="0.2 0.2 0.22 1" mass="0.03" '
                                         f'friction="2 0.05 0.001" condim="4" contype="2" conaffinity="0"/>')
            body_xml.append(t + '</body>')
    body_xml.append(ind + '</body>')
    for d in range(depth, 0, -1):
        body_xml.append(indent * (d + 1) + '</body>')

    # objects: random non overlapping positions
    placed: dict[str, np.ndarray] = {}
    tray_xy = [np.array(tr.pos) for tr in scene.trays]
    (x0, x1), (y0, y1) = scene.object_region
    obj_xml = []
    for o in scene.objects:
        if o.pos is not None:
            p = np.array(o.pos)
        else:
            for _ in range(500):
                p = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
                if all(np.linalg.norm(p - q) > 0.09 for q in placed.values()) and \
                        all(np.linalg.norm(p - q) > 0.11 for q in tray_xy):
                    break
        placed[o.name] = p
        rgb = COLORS[o.color]
        yaw = rng.uniform(-0.6, 0.6)
        obj_xml.append(f'    <body name="{o.name}" pos="{p[0]:.4f} {p[1]:.4f} {o.half + 0.001:.4f}" '
                       f'euler="0 0 {yaw:.3f}">\n      <freejoint name="{o.name}"/>\n'
                       f'      <geom name="{o.name}" type="box" size="{o.half} {o.half} {o.half}" '
                       f'rgba="{_fmt(rgb)} 1" mass="0.05" friction="1.5 0.05 0.001" condim="4" contype="1" conaffinity="3"/>\n    </body>')
    tray_xml = []
    for tr in scene.trays:
        rgb = COLORS[tr.color]
        tray_xml.append(f'    <geom name="{tr.name}" type="box" pos="{tr.pos[0]} {tr.pos[1]} 0.002" '
                        f'size="{tr.half} {tr.half} 0.002" rgba="{_fmt(rgb)} 1" contype="1" conaffinity="1"/>')
    zone_xml = []
    for z in scene.keep_out:
        c = (np.array(z.lo) + np.array(z.hi)) / 2
        h = (np.array(z.hi) - np.array(z.lo)) / 2
        zone_xml.append(f'    <geom name="zone_{z.name}" type="box" pos="{_fmt(c)}" size="{_fmt(h)}" '
                        f'rgba="1 0 0 0.15" contype="0" conaffinity="0"/>')

    acts = []
    for j in spec.joints:
        acts.append(f'    <position name="act_{j.name}" joint="{j.name}" kp="300" kv="25" '
                    f'ctrlrange="{j.lower:.5f} {j.upper:.5f}"/>')
    if g:
        for side in ("left", "right"):
            acts.append(f'    <position name="act_finger_{side}" joint="finger_{side}" kp="60" kv="4" '
                        f'ctrlrange="0 {g.max_width / 2:.4f}" forcerange="-15 15"/>')
    welds = []
    if g:
        for o in scene.objects:
            welds.append(f'    <weld name="grasp_{o.name}" body1="tool" body2="{o.name}" active="false" '
                         f'solref="0.01 1"/>')

    base_h = spec.joints[0].origin_xyz[2] + spec.base_xyz[2]
    xml = f"""<mujoco model="yugam_{spec.name}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual>
    <global offwidth="1280" offheight="960"/>
    <quality shadowsize="2048"/>
    <headlight ambient="0.25 0.25 0.25" diffuse="0.25 0.25 0.25" specular="0 0 0"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.62 0.58 0.52" rgb2="0.58 0.54 0.48" width="256" height="256"/>
    <material name="table" texture="grid" texrepeat="6 6" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="0.3 0 1.6" dir="0.2 0.1 -1" directional="true" diffuse="0.45 0.45 0.45" specular="0.1 0.1 0.1"/>
    <geom name="floor" type="plane" size="3 3 0.1" pos="0 0 -0.75" rgba="0.3 0.3 0.32 1"/>
    <geom name="table" type="box" pos="0.25 0 -0.02" size="0.55 0.6 0.02" material="table"/>
    <geom name="pedestal" type="cylinder" pos="{spec.base_xyz[0]} {spec.base_xyz[1]} {base_h / 2:.4f}" size="0.05 {base_h / 2:.4f}" rgba="0.3 0.3 0.35 1"/>
    <camera name="overhead" pos="0.3 0 1.05" xyaxes="0 -1 0 1 0 0" fovy="50"/>
    <camera name="front" pos="1.15 0.0 0.65" xyaxes="0 1 0 -0.45 0 0.89" fovy="50"/>
    <camera name="side" pos="0.3 -1.0 0.55" xyaxes="1 0 0 0 0.45 0.89" fovy="55"/>
{chr(10).join(tray_xml)}
{chr(10).join(zone_xml)}
{chr(10).join(body_xml)}
{chr(10).join(obj_xml)}
  </worldbody>
  <actuator>
{chr(10).join(acts)}
  </actuator>
  <equality>
{chr(10).join(welds)}
  </equality>
</mujoco>"""
    return xml, placed


class MujocoArm(ArmBackend):
    def __init__(self, spec: ArmSpec, scene: Optional[SceneConfig] = None, *, assist_grasp: bool = True,
                 chaos_drop: float = 0.0, cam_size=(640, 480), record_camera: Optional[str] = "front",
                 record_every: float = 0.08, record_size=(480, 360)):
        self.spec = spec
        self.scene = scene or SceneConfig()
        self.rng = np.random.default_rng(self.scene.seed)
        self.xml, self.start_xy = build_mjcf(spec, self.scene, self.rng)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.assist_grasp = assist_grasp
        self.chaos_drop = chaos_drop
        self._held: Optional[str] = None
        self._drop_pending = False
        self.cam_size = cam_size
        self._renderers: dict = {}
        self.frames: list[np.ndarray] = []
        self.record_camera = record_camera
        self.record_every = record_every
        self.record_size = record_size
        self._since_frame = 1e9
        self.sim_time_moving = 0.0

        m = self.model
        self.jids = [m.joint(j.name).id for j in spec.joints]
        self.qadr = [m.jnt_qposadr[i] for i in self.jids]
        self.dadr = [m.jnt_dofadr[i] for i in self.jids]
        self.aids = [m.actuator(f"act_{j.name}").id for j in spec.joints]
        self.has_gripper = spec.gripper is not None
        if self.has_gripper:
            self.finger_q = [m.jnt_qposadr[m.joint(f"finger_{s}").id] for s in ("left", "right")]
            self.finger_a = [m.actuator(f"act_finger_{s}").id for s in ("left", "right")]
        self.tool_bid = m.body("tool").id
        self.obj_names = [o.name for o in self.scene.objects]
        self.weld_ids = {o: m.equality(f"grasp_{o}").id for o in self.obj_names} if self.has_gripper else {}
        self.reset()

    # ------------------------------------------------------------ basics
    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        q = self.spec.home_q()
        for a, qi, aid in zip(self.qadr, q, self.aids):
            self.data.qpos[a] = qi
            self.data.ctrl[aid] = qi
        if self.has_gripper:
            w = self.spec.gripper.max_width / 2
            for a, aid in zip(self.finger_q, self.finger_a):
                self.data.qpos[a] = w
                self.data.ctrl[aid] = w
        self.data.eq_active[:] = 0
        self._held = None
        mujoco.mj_forward(self.model, self.data)
        self._step(0.3, record=False)
        self.frames = []

    def _step(self, seconds: float, record: bool = True):
        n = max(int(round(seconds / self.model.opt.timestep)), 1)
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
            if record and self.record_camera:
                self._since_frame += self.model.opt.timestep
                if self._since_frame >= self.record_every:
                    self._since_frame = 0.0
                    w, h = self.record_size
                    self.frames.append(self.render(self.record_camera, w, h))

    def get_joints(self) -> np.ndarray:
        return np.array([self.data.qpos[a] for a in self.qadr])

    def follow_joint_path(self, path: np.ndarray, dt: float) -> None:
        for k, q in enumerate(path):
            for aid, qi in zip(self.aids, q):
                self.data.ctrl[aid] = qi
            self._step(dt)
            self.sim_time_moving += dt
            if self._drop_pending and self._held and k > len(path) // 3:
                self._release_weld()  # the cube slips out
                self._drop_pending = False
        self._step(0.25)  # settle

    # ------------------------------------------------------------ gripper
    def gripper_width(self) -> float:
        if not self.has_gripper:
            return 0.0
        return float(sum(self.data.qpos[a] for a in self.finger_q))

    def set_gripper(self, width: float) -> float:
        if not self.has_gripper:
            return 0.0
        g = self.spec.gripper
        half = float(np.clip(width, g.min_width, g.max_width)) / 2
        closing = half * 2 < self.gripper_width() - 1e-3
        if not closing:
            self._release_weld()
        for aid in self.finger_a:
            self.data.ctrl[aid] = half
        self._step(0.6)
        if closing:
            self._maybe_attach()
        return self.gripper_width()

    def _object_in_tool(self, name) -> np.ndarray:
        Tt = self.data.xmat[self.tool_bid].reshape(3, 3)
        bid = self.model.body(name).id
        return Tt.T @ (self.data.xpos[bid] - self.data.xpos[self.tool_bid])

    def _maybe_attach(self):
        w = self.gripper_width()
        for name in self.obj_names:
            p = self._object_in_tool(name)
            half = next(o.half for o in self.scene.objects if o.name == name)
            between = abs(p[0]) < half + 0.012 and abs(p[1]) < w / 2 + 0.01 and abs(p[2]) < half + 0.025
            if between and w > half:  # fingers stopped on the cube
                self._held = name
                if self.assist_grasp:
                    self._attach_weld(name)
                if self.chaos_drop > 0 and self.rng.random() < self.chaos_drop:
                    self._drop_pending = True
                return
        self._held = None

    def _attach_weld(self, name):
        eid = self.weld_ids[name]
        bid = self.model.body(name).id
        Rt = self.data.xmat[self.tool_bid].reshape(3, 3)
        Ro = self.data.xmat[bid].reshape(3, 3)
        relpos = Rt.T @ (self.data.xpos[bid] - self.data.xpos[self.tool_bid])
        relq = _quat_from_R(Rt.T @ Ro)
        # weld eq_data: anchor(3), relpose pos(3), relpose quat(4), torquescale(1)
        self.model.eq_data[eid][0:3] = 0.0
        self.model.eq_data[eid][3:6] = relpos
        self.model.eq_data[eid][6:10] = relq
        self.model.eq_data[eid][10] = 1.0
        self.data.eq_active[eid] = 1

    def _release_weld(self):
        self.data.eq_active[:] = 0
        if self._held and self.gripper_width() < 0.01:
            self._held = None

    def holding(self) -> Optional[str]:
        if not self._held:
            return None
        # still physically near the fingers?
        p = self._object_in_tool(self._held)
        if np.linalg.norm(p) > 0.06:
            self._held = None
        return self._held

    # ------------------------------------------------------------ cameras
    def camera_names(self) -> list[str]:
        return ["overhead", "front", "side", "wrist"]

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

    # ------------------------------------------------------------ truth (for scoring only)
    def ground_truth_objects(self) -> dict:
        out = {}
        for n in self.obj_names:
            out[n] = self.data.xpos[self.model.body(n).id].copy()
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
