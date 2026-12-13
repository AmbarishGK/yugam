"""Safety guard. Every motion command goes through check_path() before it runs.

The guard is plain geometry, so it is fast, predictable and easy to explain.
It never trusts the LLM. Checks:
  1. joint limits (with a margin)
  2. joint speed: the path is slowed down to respect each joint max velocity
  3. max joint jump per command (stops wild commands)
  4. workspace box for the tool point
  5. floor / table: no joint or tool point below a minimum height
  6. keep-out zones (boxes, for example where a person stands)
  7. other arms: keeps a minimum gap between this arm's links and every
     other arm's links (the gripper segments are allowed to meet, for handovers)
  8. optional human approval for each motion
Workspace box is in this arm's base frame; keep-out zones are in the world frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from ..robot.kinematics import Kinematics


@dataclass
class Box:
    name: str
    lo: tuple[float, float, float]
    hi: tuple[float, float, float]

    def contains(self, p, pad: float = 0.0) -> bool:
        p = np.asarray(p)
        return bool(np.all(p >= np.array(self.lo) - pad) and np.all(p <= np.array(self.hi) + pad))


@dataclass
class SafetyConfig:
    joint_margin_rad: float = 0.02
    max_joint_jump_rad: float = 3.2
    speed_scale: float = 1.0          # 1.0 = use each joint max_vel, lower is slower
    workspace: Box = field(default_factory=lambda: Box("workspace", (-0.15, -0.6, -0.005), (0.75, 0.6, 0.8)))
    min_tool_z: float = 0.004         # tool point (between fingertips) must stay above this
    min_link_z: float = 0.03          # other joints must stay above this (except the base joints)
    keep_out: list[Box] = field(default_factory=list)
    keep_out_pad: float = 0.03
    require_approval: bool = False    # ask a human in the terminal before each motion
    # other arms: each callable returns that arm's link points (world), joint origins + tool point
    other_arms: list[Callable[[], np.ndarray]] = field(default_factory=list)
    min_arm_clearance: float = 0.07   # meters between link center lines (capsule radius is ~2.5 cm)
    # hard joint speed cap checked on the dense path sent to the motors (limits.py), None = off
    max_step_deg: Optional[float] = None
    step_window_s: float = 0.1

    @classmethod
    def blupe(cls, workspace: Optional[Box] = None, **kw) -> "SafetyConfig":
        """The RoboHouse / BluPe evaluation limits: max 20 deg per 100 ms on every joint, plus the
        workspace box. Set the real box from the station docs (BLUPE_WORKSPACE in .env)."""
        from .limits import BLUPE_MAX_STEP_DEG, BLUPE_STEP_WINDOW_S
        cfg = cls(max_step_deg=BLUPE_MAX_STEP_DEG, step_window_s=BLUPE_STEP_WINDOW_S, **kw)
        if workspace is not None:
            cfg.workspace = workspace
        return cfg


@dataclass
class Verdict:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    duration: float = 0.0

    def to_dict(self) -> dict:
        return {"allowed": self.ok, "reasons": self.reasons, "duration_s": round(self.duration, 2)}


class SafetyGuard:
    def __init__(self, kin: Kinematics, config: Optional[SafetyConfig] = None):
        self.kin = kin
        self.cfg = config or SafetyConfig()
        self.blocked_count = 0
        self.block_log: list[list[str]] = []   # reasons of every blocked command, for the run report
        self.checked_count = 0

    def min_duration(self, q_from, q_to) -> float:
        dq = np.abs(np.asarray(q_to) - np.asarray(q_from))
        vmax = self.kin.spec.max_vel * self.cfg.speed_scale
        if self.cfg.max_step_deg:   # smooth moves peak at 1.5x the mean speed, so plan under cap / 1.5
            vmax = np.minimum(vmax, np.radians(self.cfg.max_step_deg) / self.cfg.step_window_s / 1.6)
        return float(np.max(dq / vmax)) if len(dq) else 0.0

    def check_config(self, q) -> list[str]:
        spec = self.kin.spec
        q = np.asarray(q)
        reasons = []
        m = self.cfg.joint_margin_rad
        for i, j in enumerate(spec.joints):
            if q[i] < j.lower + m - 1e-9 or q[i] > j.upper - m + 1e-9:
                reasons.append(f"joint '{j.name}' = {np.degrees(q[i]):.1f} deg is outside its limits "
                               f"[{np.degrees(j.lower):.0f}, {np.degrees(j.upper):.0f}]")
        pts = self.kin.link_points(q)
        tool = pts[-1]
        if not self.cfg.workspace.contains(self.kin.to_base(tool)):
            reasons.append(f"tool point {np.round(tool, 3).tolist()} is outside the workspace box")
        if tool[2] < self.cfg.min_tool_z:
            reasons.append(f"tool point z = {tool[2]:.3f} m is below the table limit {self.cfg.min_tool_z} m")
        # skip the first two joints: they sit on the base
        for k, p in enumerate(pts[2:-1], start=2):
            if p[2] < self.cfg.min_link_z:
                reasons.append(f"joint {spec.joints[k].name} would go below the table (z = {p[2]:.3f} m)")
        for box in self.cfg.keep_out:
            for p in pts[1:]:
                if box.contains(p, self.cfg.keep_out_pad):
                    reasons.append(f"arm would enter keep-out zone '{box.name}'")
                    break
        for k, other in enumerate(self.cfg.other_arms):
            d = arm_distance(pts, other())
            if d < self.cfg.min_arm_clearance:
                reasons.append(f"arm would come within {d * 100:.1f} cm of another arm "
                               f"(minimum {self.cfg.min_arm_clearance * 100:.0f} cm)")
        return reasons

    def check_path(self, q_from, q_to, n_checks: int = 20) -> Verdict:
        """Check a straight joint space move. Returns a Verdict with the safe duration."""
        self.checked_count += 1
        q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
        reasons: list[str] = []
        jump = float(np.max(np.abs(q_to - q_from))) if len(q_to) else 0.0
        if jump > self.cfg.max_joint_jump_rad:
            reasons.append(f"joint jump {np.degrees(jump):.0f} deg is larger than the limit "
                           f"{np.degrees(self.cfg.max_joint_jump_rad):.0f} deg; use smaller steps")
        # end config first (clear message), then the path in between
        reasons += self.check_config(q_to)
        if not reasons:
            for s in np.linspace(0, 1, n_checks)[1:-1]:
                r = self.check_config(q_from + s * (q_to - q_from))
                if r:
                    reasons += [f"on the way: {x}" for x in r[:2]]
                    break
        if not reasons and self.cfg.require_approval:
            tool = np.round(self.kin.tcp(q_to), 3).tolist()
            ans = input(f"[safety] approve move to tool point {tool}? [y/N] ").strip().lower()
            if ans not in ("y", "yes"):
                reasons.append("human operator did not approve the move")
        ok = not reasons
        if not ok:
            self.blocked_count += 1
            self.block_log.append(reasons[:3])
        return Verdict(ok=ok, reasons=reasons, duration=max(self.min_duration(q_from, q_to), 0.2))


def _seg_dist(p1, q1, p2, q2) -> float:
    """Shortest distance between segments p1-q1 and p2-q2."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a < 1e-12 and e < 1e-12:
        return float(np.linalg.norm(r))
    if a < 1e-12:
        s, t = 0.0, np.clip(f / e, 0, 1)
    else:
        c = d1 @ r
        if e < 1e-12:
            t, s = 0.0, np.clip(-c / a, 0, 1)
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0:
                t, s = 0.0, np.clip(-c / a, 0, 1)
            elif t > 1:
                t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def arm_distance(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    """Min distance between two arms given as polylines (joint origins + tool point).
    The last segment of each arm (wrist to gripper tip) is skipped so grippers may meet."""
    best = np.inf
    for i in range(len(pts_a) - 2):
        for j in range(len(pts_b) - 2):
            best = min(best, _seg_dist(pts_a[i], pts_a[i + 1], pts_b[j], pts_b[j + 1]))
    return float(best)
