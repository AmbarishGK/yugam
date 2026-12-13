"""Robot = backend + kinematics + safety guard.

This is the only object that moves the arm. Every move is checked by the
SafetyGuard first, then sent to the backend as a smooth joint path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..safety.guard import SafetyConfig, SafetyGuard
from .base import ArmBackend
from .kinematics import Kinematics

DOWN = np.array([0.0, 0.0, -1.0])


@dataclass
class MoveResult:
    ok: bool
    message: str
    reasons: list[str] = field(default_factory=list)
    tool_pos: Optional[list[float]] = None

    def to_dict(self) -> dict:
        d = {"ok": self.ok, "message": self.message}
        if self.reasons:
            d["reasons"] = self.reasons
        if self.tool_pos is not None:
            d["tool_pos"] = [round(x, 4) for x in self.tool_pos]
        return d


def _smooth_path(q0, q1, duration, dt) -> np.ndarray:
    n = max(int(np.ceil(duration / dt)), 2)
    s = np.linspace(0, 1, n)
    s = 3 * s ** 2 - 2 * s ** 3  # smoothstep: zero speed at both ends
    return q0[None, :] + s[:, None] * (q1 - q0)[None, :]


class Robot:
    def __init__(self, backend: ArmBackend, safety: Optional[SafetyConfig] = None, control_dt: float = 0.02):
        self.backend = backend
        self.spec = backend.spec
        self.kin = Kinematics(self.spec)
        self.guard = SafetyGuard(self.kin, safety)
        self.dt = control_dt

    # -------------------------------------------------------------- state
    @property
    def dof(self) -> int:
        return self.spec.dof

    def joints(self) -> np.ndarray:
        return self.backend.get_joints()

    def tool_pose(self) -> np.ndarray:
        return self.kin.fk(self.joints())

    def state(self) -> dict:
        q = self.joints()
        T = self.kin.fk(q)
        return {
            "arm": self.spec.name,
            "dof": self.dof,
            "joint_names": self.spec.joint_names,
            "joints_deg": [round(float(np.degrees(x)), 1) for x in q],
            "tool_pos_m": [round(float(x), 4) for x in T[:3, 3]],
            "tool_points_down": bool(T[2, 2] < -0.95),
            "gripper_width_m": round(self.backend.gripper_width(), 4),
            "holding": self.backend.holding(),
        }

    # -------------------------------------------------------------- motion
    def move_joints(self, q_target, speed: float = 1.0) -> MoveResult:
        q0 = self.joints()
        q1 = np.asarray(q_target, dtype=float)
        if q1.shape != (self.dof,):
            return MoveResult(False, f"expected {self.dof} joint values, got {q1.size}")
        v = self.guard.check_path(q0, q1)
        if not v.ok:
            return MoveResult(False, "blocked by safety guard", v.reasons, self.kin.tcp(q0).tolist())
        dur = v.duration / max(min(speed, 1.0), 0.05)
        self.backend.follow_joint_path(_smooth_path(q0, q1, dur, self.dt), self.dt)
        return MoveResult(True, "moved", tool_pos=self.kin.tcp(self.joints()).tolist())

    def move_to(self, pos, approach=DOWN, speed: float = 1.0) -> MoveResult:
        """Joint space move to a tool position. approach=None means any orientation."""
        r = self.kin.ik(pos, approach=approach, q0=self.joints())
        if not r.success:
            return MoveResult(False, f"no IK solution for {np.round(pos, 3).tolist()} "
                                     f"(closest error {r.pos_err * 100:.1f} cm); target may be out of reach")
        return self.move_joints(r.q, speed)

    def move_linear(self, pos, approach=DOWN, step: float = 0.02, speed: float = 0.6) -> MoveResult:
        """Straight line tool move (used for approach and lift). Every waypoint is IK + guard checked."""
        q = self.joints()
        p0 = self.kin.tcp(q)
        p1 = np.asarray(pos, dtype=float)
        n = max(int(np.ceil(np.linalg.norm(p1 - p0) / step)), 1)
        waypoints = [q]
        for s in np.linspace(0, 1, n + 1)[1:]:
            r = self.kin.ik(p0 + s * (p1 - p0), approach=approach, q0=waypoints[-1], restarts=0)
            if not r.success:
                return MoveResult(False, f"straight line path leaves the reachable space at "
                                         f"{np.round(p0 + s * (p1 - p0), 3).tolist()}")
            v = self.guard.check_path(waypoints[-1], r.q, n_checks=4)
            if not v.ok:
                return MoveResult(False, "blocked by safety guard", v.reasons, p0.tolist())
            waypoints.append(r.q)
        # time each segment by the guard speed limits
        path = [waypoints[0][None, :]]
        for a, b in zip(waypoints[:-1], waypoints[1:]):
            dur = max(self.guard.min_duration(a, b), 0.03) / max(min(speed, 1.0), 0.05)
            seg = np.linspace(a, b, max(int(np.ceil(dur / self.dt)), 1) + 1)[1:]
            path.append(seg)
        self.backend.follow_joint_path(np.vstack(path), self.dt)
        return MoveResult(True, "moved", tool_pos=self.kin.tcp(self.joints()).tolist())

    def home(self) -> MoveResult:
        return self.move_joints(self.spec.home_q())

    # -------------------------------------------------------------- gripper
    def open_gripper(self, width: Optional[float] = None) -> dict:
        if self.spec.gripper is None:
            return {"ok": False, "message": "this arm has no gripper"}
        w = self.backend.set_gripper(width if width is not None else self.spec.gripper.max_width)
        return {"ok": True, "width_m": round(w, 4)}

    def close_gripper(self) -> dict:
        if self.spec.gripper is None:
            return {"ok": False, "message": "this arm has no gripper"}
        w = self.backend.set_gripper(self.spec.gripper.min_width)
        held = self.backend.holding()
        return {"ok": True, "width_m": round(w, 4), "holding": held,
                "note": "fingers stopped on an object" if w > 0.005 else "fingers closed on nothing"}
