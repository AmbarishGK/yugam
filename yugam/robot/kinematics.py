"""Forward and inverse kinematics for any serial arm (numpy only, no sim needed).

IK uses damped least squares (Levenberg-Marquardt style) with joint limit
clamping and random restarts. It works for 3 to N joints:
  * position only, or
  * position + "tool points along a direction" (for example straight down),
    which needs at least 4 joints with a wrist.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .spec import ArmSpec, _make_T


@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    pos_err: float
    axis_err_deg: float
    iters: int


def _axis_rot(axis, angle) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    x, y, z = a
    c, s = np.cos(angle), np.sin(angle)
    C = 1 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


class Kinematics:
    def __init__(self, spec: ArmSpec):
        self.spec = spec
        self._origins = [_make_T(np.array(j.origin_xyz), np.array(j.origin_rpy)) for j in spec.joints]
        self._origins[0] = _make_T(np.array(spec.base_xyz), np.zeros(3)) @ self._origins[0]
        self._tool = _make_T(np.array(spec.tool_xyz), np.array(spec.tool_rpy))

    # ------------------------------------------------------------- FK
    def frames(self, q) -> tuple[list[np.ndarray], np.ndarray]:
        """Return (joint frames after rotation, tool frame). Each frame is 4x4 in world."""
        T = np.eye(4)
        out = []
        for Ti, j, qi in zip(self._origins, self.spec.joints, q):
            T = T @ Ti
            R = np.eye(4)
            R[:3, :3] = _axis_rot(j.axis, qi)
            T = T @ R
            out.append(T.copy())
        return out, T @ self._tool

    def fk(self, q) -> np.ndarray:
        """4x4 tool pose in world."""
        return self.frames(q)[1]

    def tcp(self, q) -> np.ndarray:
        return self.fk(q)[:3, 3]

    def link_points(self, q) -> np.ndarray:
        """Joint origins + tool point (for collision / workspace checks)."""
        frames, tool = self.frames(q)
        return np.array([F[:3, 3] for F in frames] + [tool[:3, 3]])

    def jacobian(self, q) -> tuple[np.ndarray, np.ndarray]:
        """Geometric Jacobian (linear 3xN, angular 3xN) at the tool point."""
        frames, tool = self.frames(q)
        p = tool[:3, 3]
        Jv = np.zeros((3, self.spec.dof))
        Jw = np.zeros((3, self.spec.dof))
        for i, (F, j) in enumerate(zip(frames, self.spec.joints)):
            w = F[:3, :3] @ (np.asarray(j.axis, dtype=float) / np.linalg.norm(j.axis))
            Jw[:, i] = w
            Jv[:, i] = np.cross(w, p - F[:3, 3])
        return Jv, Jw

    # ------------------------------------------------------------- IK
    def ik(self, target_pos, approach: Optional[np.ndarray] = None, q0=None, *,
           pos_tol=2e-3, axis_tol_deg=4.0, max_iters=300, restarts=8,
           approach_weight=0.3, seed: int = 0) -> IKResult:
        """Solve for joints that put the tool at target_pos.

        approach: unit vector the tool z axis should point along (e.g. [0,0,-1] for top down).
        It is used only when the arm has >= 4 joints.
        """
        target = np.asarray(target_pos, dtype=float)
        lo, hi = self.spec.lower, self.spec.upper
        use_axis = approach is not None and self.spec.dof >= 4
        a_des = None if approach is None else np.asarray(approach, dtype=float) / np.linalg.norm(approach)
        rng = np.random.default_rng(seed)
        starts = [np.clip(np.asarray(q0 if q0 is not None else self.spec.home_q(), dtype=float), lo, hi)]
        starts.append(np.clip(self.spec.home_q(), lo, hi))
        for _ in range(restarts):
            starts.append(rng.uniform(lo * 0.7, hi * 0.7))

        best: Optional[IKResult] = None
        for q in starts:
            q = q.copy()
            lam = 0.05
            for it in range(max_iters):
                T = self.fk(q)
                e_pos = target - T[:3, 3]
                Jv, Jw = self.jacobian(q)
                if use_axis:
                    a = T[:3, 2]
                    e_rot = np.cross(a, a_des)
                    # align only the approach axis: remove rotation about the axis itself
                    J = np.vstack([Jv, approach_weight * (Jw - np.outer(a_des, a_des) @ Jw)])
                    e = np.concatenate([e_pos, approach_weight * e_rot])
                else:
                    J, e = Jv, e_pos
                if np.linalg.norm(e_pos) < pos_tol and (not use_axis or np.linalg.norm(e_rot) < np.sin(np.deg2rad(axis_tol_deg))):
                    break
                JJt = J @ J.T + (lam ** 2) * np.eye(J.shape[0])
                dq = J.T @ np.linalg.solve(JJt, e)
                n = np.linalg.norm(dq)
                if n > 0.3:
                    dq *= 0.3 / n
                q = np.clip(q + dq, lo, hi)
            res = self._score(q, target, a_des if use_axis else None, pos_tol, axis_tol_deg, it + 1)
            if best is None or (res.success and not best.success) or \
                    (res.success == best.success and res.pos_err + 0.001 * res.axis_err_deg < best.pos_err + 0.001 * best.axis_err_deg):
                best = res
            if best.success:
                # seeds are ordered: current joints first, so the first success is the
                # solution closest to where the arm already is
                break
        return best

    def _score(self, q, target, a_des, pos_tol, axis_tol_deg, iters) -> IKResult:
        T = self.fk(q)
        pe = float(np.linalg.norm(target - T[:3, 3]))
        ae = 0.0
        if a_des is not None:
            ae = float(np.degrees(np.arccos(np.clip(np.dot(T[:3, 2], a_des), -1, 1))))
        ok = pe < pos_tol * 2.5 and (a_des is None or ae < axis_tol_deg * 2)
        return IKResult(q=q, success=ok, pos_err=pe, axis_err_deg=ae, iters=iters)
