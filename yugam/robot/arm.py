"""Robot = backend + kinematics + safety guard.

This is the only object that moves the arm. Every move is checked by the
SafetyGuard first, then sent to the backend as a smooth joint path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..safety.guard import SafetyConfig, SafetyGuard
from ..safety.limits import LimitError, RateLimiter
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
        self.last_limit = None      # LimitReport of the last command (when a speed cap is set)
        self.max_step_deg_seen = 0.0   # largest joint change in any 100 ms window this run
        self.halt_check = None         # callable -> True while an operator stop is active

    # -------------------------------------------------------------- state
    @property
    def dof(self) -> int:
        return self.spec.dof

    def joints(self) -> np.ndarray:
        return self.backend.get_joints()

    def tool_pose(self) -> np.ndarray:
        return self.kin.fk(self.joints())

    def link_points(self) -> np.ndarray:
        return self.kin.link_points(self.joints())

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
    def move_joints(self, q_target, speed: float = 1.0, planned: bool = False) -> MoveResult:
        """Joint move. A direct command (planned=False) must stay under the guard's max joint jump.
        A move planned by the harness itself (IK target) may be longer: it is cut into pieces under
        the jump limit and every piece is checked by the guard before anything moves."""
        q0 = self.joints()
        q1 = np.asarray(q_target, dtype=float)
        if q1.shape != (self.dof,):
            return MoveResult(False, f"expected {self.dof} joint values, got {q1.size}")
        n = 1
        if planned:
            n = max(int(np.ceil(np.max(np.abs(q1 - q0)) / (self.guard.cfg.max_joint_jump_rad * 0.9))), 1)
        pts = [q0 + (q1 - q0) * k / n for k in range(n + 1)]
        durs = []
        for a, b in zip(pts[:-1], pts[1:]):
            v = self.guard.check_path(a, b)
            if not v.ok:
                return MoveResult(False, "blocked by safety guard", v.reasons, self.kin.tcp(q0).tolist())
            durs.append(v.duration)
        dur = sum(durs) / max(min(speed, 1.0), 0.05)
        try:
            self._send(_smooth_path(q0, q1, dur, self.dt), q0)
        except LimitError as e:
            return MoveResult(False, "blocked by safety limits", [str(e)], self.kin.tcp(q0).tolist())
        return MoveResult(True, "moved", tool_pos=self.kin.tcp(self.joints()).tolist())

    def move_to(self, pos, approach=DOWN, speed: float = 1.0, finger_axis=None) -> MoveResult:
        """Joint space move to a tool position. approach=None means any orientation."""
        q_now = self.joints()
        r = self.kin.ik(pos, approach=approach, q0=q_now, finger_axis=finger_axis)
        if not r.success:
            return MoveResult(False, f"no IK solution for {np.round(pos, 3).tolist()} "
                                     f"(closest error {r.pos_err * 100:.1f} cm); target may be out of reach")
        q = self._closest_equivalent(r.q, q_now, finger_axis is not None or approach is not None)
        return self.move_joints(q, speed, planned=True)

    def _closest_equivalent(self, q, q_now, symmetric_gripper: bool):
        """A two finger gripper turned 180 deg about its own axis grips the same way. If the last joint
        rolls about the tool axis, try q_last +- 180 deg and keep the one closest to where we are."""
        q = np.asarray(q, float).copy()
        if not symmetric_gripper or self.spec.gripper is None:
            return q
        last = self.spec.joints[-1]
        if abs(abs(float(np.dot(np.asarray(last.axis, float), [0, 0, 1]))) - 1) > 1e-6 or \
                np.linalg.norm(self.spec.tool_xyz[:2]) > 1e-6 or np.linalg.norm(self.spec.tool_rpy[:2]) > 1e-6:
            return q
        best = q
        for d in (np.pi, -np.pi):
            c = q.copy()
            c[-1] += d
            if self.spec.lower[-1] <= c[-1] <= self.spec.upper[-1] and \
                    np.max(np.abs(c - q_now)) < np.max(np.abs(best - q_now)):
                best = c
        return best

    def move_linear(self, pos, approach=DOWN, step: float = 0.02, speed: float = 0.6,
                    finger_axis=None) -> MoveResult:
        """Straight line tool move (used for approach and lift). Every waypoint is IK + guard checked."""
        q = self.joints()
        p0 = self.kin.tcp(q)
        p1 = np.asarray(pos, dtype=float)
        n = max(int(np.ceil(np.linalg.norm(p1 - p0) / step)), 1)
        waypoints = [q]
        for s in np.linspace(0, 1, n + 1)[1:]:
            r = self.kin.ik(p0 + s * (p1 - p0), approach=approach, q0=waypoints[-1], restarts=0,
                            finger_axis=finger_axis)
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
        try:
            self._send(np.vstack(path), q)
        except LimitError as e:
            return MoveResult(False, "blocked by safety limits", [str(e)], p0.tolist())
        return MoveResult(True, "moved", tool_pos=self.kin.tcp(self.joints()).tolist())

    def home(self) -> MoveResult:
        return self.move_joints(self.spec.home_q())

    def park(self) -> MoveResult:
        """Safe parking: open the gripper if empty, then go to the tucked home pose at half speed."""
        if self.spec.gripper is not None and not self.backend.holding():
            self.open_gripper()
        return self.move_joints(self.spec.home_q(), speed=0.5, planned=True)

    # -------------------------------------------------------------- the one way to the motors
    def _send(self, path: np.ndarray, q_start) -> None:
        """Every dense path goes through here. With a speed cap set (SafetyConfig.blupe), the rate
        limiter splits rows so no joint moves more than the cap in any window, and checks the
        workspace on the path itself. Raises LimitError (and sends nothing) on a workspace breach."""
        if self.halt_check is not None and self.halt_check():
            raise LimitError("stopped by the operator (press park or resume)")
        cfg = self.guard.cfg
        if cfg.max_step_deg:
            lim = RateLimiter(cfg.max_step_deg, cfg.step_window_s,
                              tcp_fn=lambda q: self.kin.to_base(self.kin.tcp(q)), workspace=cfg.workspace)
            path = lim.limit_path(path, self.dt, q_start)
            self.last_limit = lim.last
            self.max_step_deg_seen = max(self.max_step_deg_seen, lim.last.max_step_deg)
        self.backend.follow_joint_path(path, self.dt)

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
