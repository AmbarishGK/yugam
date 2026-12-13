"""Arm description that works for any number of joints.

An ArmSpec is a serial chain of revolute joints, like a URDF:
each joint has an origin (xyz + rpy) relative to the previous joint frame
and a rotation axis. The same spec drives:
  * the numpy kinematics (FK / IK)            -> yugam.robot.kinematics
  * the MuJoCo sim model (generated MJCF)     -> yugam.robot.sim_mujoco
  * real hardware backends (joint commands)   -> yugam.robot.hardware

Presets: arm3, arm4, arm5, arm6, arm7. You can also load any serial arm
from a URDF file with ArmSpec.from_urdf().
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

DEG = math.pi / 180.0


@dataclass
class JointSpec:
    name: str
    origin_xyz: tuple[float, float, float]
    axis: tuple[float, float, float]
    lower: float
    upper: float
    origin_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    max_vel: float = 1.5  # rad/s


@dataclass
class GripperSpec:
    """Simple two finger parallel gripper. Width is the gap between fingers in meters."""
    max_width: float = 0.08
    min_width: float = 0.0
    finger_length: float = 0.05


@dataclass
class ArmSpec:
    name: str
    joints: list[JointSpec]
    # Offset from the last joint frame to the tool center point (between the fingertips).
    # The tool z axis is the approach direction (it points out of the gripper).
    tool_xyz: tuple[float, float, float] = (0.0, 0.0, 0.10)
    tool_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    base_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    base_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)  # where the arm base sits in the world
    gripper: Optional[GripperSpec] = field(default_factory=GripperSpec)
    home: Optional[list[float]] = None
    link_radius: float = 0.025

    @property
    def dof(self) -> int:
        return len(self.joints)

    @property
    def joint_names(self) -> list[str]:
        return [j.name for j in self.joints]

    @property
    def lower(self) -> np.ndarray:
        return np.array([j.lower for j in self.joints])

    @property
    def upper(self) -> np.ndarray:
        return np.array([j.upper for j in self.joints])

    @property
    def max_vel(self) -> np.ndarray:
        return np.array([j.max_vel for j in self.joints])

    def base_T(self) -> np.ndarray:
        return _make_T(np.array(self.base_xyz, float), np.array(self.base_rpy, float))

    def placed(self, xyz=(0.0, 0.0, 0.0), yaw: float = 0.0, name: Optional[str] = None) -> "ArmSpec":
        """Copy of this arm with its base moved to xyz and turned by yaw (radians)."""
        import copy
        s = copy.deepcopy(self)
        s.base_xyz = tuple(float(x) for x in xyz)
        s.base_rpy = (0.0, 0.0, float(yaw))
        if name:
            s.name = name
        return s

    def home_q(self) -> np.ndarray:
        if self.home is not None:
            return np.array(self.home, dtype=float)
        return np.clip(np.zeros(self.dof), self.lower, self.upper)

    def reach(self) -> float:
        """Rough max reach from the first joint (sum of link lengths)."""
        total = sum(float(np.linalg.norm(j.origin_xyz)) for j in self.joints[1:])
        return total + float(np.linalg.norm(self.tool_xyz))

    def summary(self) -> dict:
        return {
            "name": self.name,
            "dof": self.dof,
            "joints": [
                {"name": j.name, "lower_deg": round(j.lower / DEG, 1), "upper_deg": round(j.upper / DEG, 1)}
                for j in self.joints
            ],
            "has_gripper": self.gripper is not None,
            "approx_reach_m": round(self.reach(), 3),
        }

    # ------------------------------------------------------------------ URDF
    @staticmethod
    def from_urdf(path: str, base_link: Optional[str] = None, tip_link: Optional[str] = None,
                  tool_xyz=(0.0, 0.0, 0.0), name: Optional[str] = None,
                  skip_joints: tuple[str, ...] = ()) -> "ArmSpec":
        """Load a serial arm from a URDF. Fixed joints are folded into the next joint origin.

        Only revolute / continuous joints become arm joints. Joints named in
        skip_joints (for example a gripper joint) stop the chain.
        """
        root = ET.parse(path).getroot()
        joints = root.findall("joint")
        child_of = {j.find("child").get("link"): j for j in joints}
        children = {}
        for j in joints:
            children.setdefault(j.find("parent").get("link"), []).append(j)
        links = [l.get("name") for l in root.findall("link")]
        if base_link is None:
            base_link = next(l for l in links if l not in child_of)
        # walk down the chain
        chain = []
        link = base_link
        while link in children:
            nxt = [j for j in children[link] if j.get("name") not in skip_joints]
            if not nxt:
                break
            j = nxt[0]
            chain.append(j)
            link = j.find("child").get("link")
            if tip_link and link == tip_link:
                break

        def _vec(el, attr, default):
            if el is None or el.get(attr) is None:
                return np.array(default, dtype=float)
            return np.array([float(x) for x in el.get(attr).split()])

        out: list[JointSpec] = []
        pending = np.eye(4)  # accumulated fixed transforms
        for j in chain:
            o = j.find("origin")
            T = _make_T(_vec(o, "xyz", [0, 0, 0]), _vec(o, "rpy", [0, 0, 0]))
            jt = j.get("type")
            if jt in ("revolute", "continuous"):
                T = pending @ T
                pending = np.eye(4)
                lim = j.find("limit")
                lo = float(lim.get("lower", -math.pi)) if lim is not None and jt == "revolute" else -math.pi
                hi = float(lim.get("upper", math.pi)) if lim is not None and jt == "revolute" else math.pi
                vel = float(lim.get("velocity", 1.5)) if lim is not None else 1.5
                xyz = tuple(T[:3, 3])
                rpy = tuple(_rot_to_rpy(T[:3, :3]))
                out.append(JointSpec(j.get("name"), xyz, tuple(_vec(j.find("axis"), "xyz", [1, 0, 0])),
                                     lo, hi, rpy, min(vel, 3.0)))
            else:
                pending = pending @ T
        if not out:
            raise ValueError(f"No revolute joints found in {path}")
        tool = pending @ _make_T(np.array(tool_xyz, dtype=float), np.zeros(3))
        return ArmSpec(name=name or root.get("name", "urdf_arm"), joints=out,
                       tool_xyz=tuple(tool[:3, 3]), tool_rpy=tuple(_rot_to_rpy(tool[:3, :3])))

    def to_urdf(self) -> str:
        """Export this spec as a minimal URDF (kinematics only)."""
        lines = [f'<robot name="{self.name}">', '  <link name="base"/>']
        parent = "base"
        for i, j in enumerate(self.joints):
            child = f"link{i + 1}"
            lines.append(f'  <link name="{child}"/>')
            lines.append(f'  <joint name="{j.name}" type="revolute">')
            lines.append(f'    <parent link="{parent}"/><child link="{child}"/>')
            xyz = j.origin_xyz if i else tuple(np.add(j.origin_xyz, self.base_xyz))
            lines.append('    <origin xyz="%g %g %g" rpy="%g %g %g"/>' % (*xyz, *j.origin_rpy))
            lines.append('    <axis xyz="%g %g %g"/>' % tuple(j.axis))
            lines.append(f'    <limit lower="{j.lower:g}" upper="{j.upper:g}" velocity="{j.max_vel:g}" effort="10"/>')
            lines.append('  </joint>')
            parent = child
        lines.append('  <link name="tool"/>')
        lines.append('  <joint name="tool_fixed" type="fixed">')
        lines.append(f'    <parent link="{parent}"/><child link="tool"/>')
        lines.append('    <origin xyz="%g %g %g" rpy="%g %g %g"/>' % (*self.tool_xyz, *self.tool_rpy))
        lines.append('  </joint>')
        lines.append('</robot>')
        return "\n".join(lines)


# ---------------------------------------------------------------- helpers
def _rpy_to_rot(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    # URDF convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _rot_to_rpy(R) -> np.ndarray:
    sp = -R[2, 0]
    sp = max(-1.0, min(1.0, sp))
    p = math.asin(sp)
    if abs(math.cos(p)) > 1e-6:
        r = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(R[1, 0], R[0, 0])
    else:
        r = math.atan2(-R[1, 2], R[1, 1])
        y = 0.0
    return np.array([r, p, y])


def _make_T(xyz, rpy) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = _rpy_to_rot(rpy)
    T[:3, 3] = xyz
    return T


# ---------------------------------------------------------------- presets
_Z, _Y = (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)


def _j(name, z_offset, axis, lo_deg, hi_deg, vel=1.5):
    return JointSpec(name, (0.0, 0.0, z_offset), axis, lo_deg * DEG, hi_deg * DEG, max_vel=vel)


def make_preset(name: str) -> ArmSpec:
    """Built in arms. All start pointing straight up at q = 0.

    arm3: yaw, shoulder, elbow                     (position only, no wrist)
    arm4: yaw, shoulder, elbow, wrist pitch        (can point the gripper down)
    arm5: arm4 + wrist roll                        (SO-101 like layout)
    arm6: yaw, shoulder, elbow, forearm roll, wrist pitch, wrist roll
    arm7: yaw, shoulder, upper arm roll, elbow, forearm roll, wrist pitch, wrist roll
    """
    base, upper, fore = 0.12, 0.26, 0.24
    yaw = _j("base_yaw", base * 0.5, _Z, -170, 170)
    sh = _j("shoulder_pitch", base * 0.5, _Y, -110, 110)
    if name == "arm3":
        joints = [yaw, sh, _j("elbow_pitch", upper, _Y, -150, 150)]
        tool = (0.0, 0.0, fore)
        home = [0.0, 0.5, 1.2]
    elif name == "arm4":
        joints = [yaw, sh, _j("elbow_pitch", upper, _Y, -150, 150), _j("wrist_pitch", fore, _Y, -130, 130)]
        tool = (0.0, 0.0, 0.13)
        home = [0.0, 0.3, 1.3, 1.4]
    elif name == "arm5":
        joints = [yaw, sh, _j("elbow_pitch", upper, _Y, -150, 150), _j("wrist_pitch", fore, _Y, -130, 130),
                  _j("wrist_roll", 0.04, _Z, -170, 170, 2.5)]
        tool = (0.0, 0.0, 0.09)
        home = [0.0, 0.3, 1.3, 1.4, 0.0]
    elif name == "arm6":
        joints = [yaw, sh, _j("elbow_pitch", upper, _Y, -150, 150), _j("forearm_roll", fore * 0.5, _Z, -170, 170, 2.0),
                  _j("wrist_pitch", fore * 0.5, _Y, -130, 130), _j("wrist_roll", 0.04, _Z, -170, 170, 2.5)]
        tool = (0.0, 0.0, 0.09)
        home = [0.0, 0.3, 1.3, 0.0, 1.4, 0.0]
    elif name == "arm7":
        joints = [yaw, sh, _j("upperarm_roll", upper * 0.5, _Z, -170, 170, 2.0),
                  _j("elbow_pitch", upper * 0.5, _Y, -150, 150), _j("forearm_roll", fore * 0.5, _Z, -170, 170, 2.0),
                  _j("wrist_pitch", fore * 0.5, _Y, -130, 130), _j("wrist_roll", 0.04, _Z, -170, 170, 2.5)]
        tool = (0.0, 0.0, 0.09)
        home = [0.0, 0.3, 0.0, 1.3, 0.0, 1.4, 0.0]
    elif name == "so101":
        # Rough SO-101 sizes (meters) with LeRobot joint names. Good for planning in sim and dry runs.
        # For the real arm, load the official URDF instead: --arm path/to/so101.urdf
        joints = [_j("shoulder_pan", 0.06, _Z, -110, 110), _j("shoulder_lift", 0.05, _Y, -100, 100),
                  _j("elbow_flex", 0.116, _Y, -100, 100), _j("wrist_flex", 0.135, _Y, -100, 100),
                  _j("wrist_roll", 0.03, _Z, -160, 160, 2.5)]
        tool = (0.0, 0.0, 0.08)
        home = [0.0, 0.6, 1.2, 1.2, 0.0]
    else:
        raise ValueError(f"Unknown arm preset '{name}'. Use one of {PRESETS} or a URDF path.")
    spec = ArmSpec(name=name, joints=joints, tool_xyz=tool, home=home)
    # tuck the arm back so the overhead camera can see the table
    from .kinematics import Kinematics
    tuck = TUCK_POS if name != "so101" else (0.12, 0.0, 0.12)
    r = Kinematics(spec).ik(tuck, approach=[0, 0, -1] if spec.dof >= 4 else None, q0=home)
    if r.success:
        spec.home = [float(x) for x in r.q]
    return spec


TUCK_POS = (0.10, 0.0, 0.30)
PRESETS = ("arm3", "arm4", "arm5", "arm6", "arm7", "so101")


def load_arm(name_or_path: str, **urdf_kwargs) -> ArmSpec:
    """Preset name (arm3..arm7, so101) or a path to a .urdf file."""
    if name_or_path.endswith(".urdf"):
        return ArmSpec.from_urdf(name_or_path, **urdf_kwargs)
    return make_preset(name_or_path)
