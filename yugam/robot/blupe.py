"""BluPe runner backend for the RoboHouse Track 2 live stations (YAM dual arms, SO-101).

STATUS: a stub with a working dry run. We do NOT have the BluPe API docs yet, so there are no
endpoints, message formats or auth here, on purpose. Do not guess them. When the docs arrive, fill
in the methods of BluPeRemoteTransport (marked TODO) and nothing else has to change: the agent,
skills, perception, memory and the dashboard already talk to BluPeArm like to any other arm.

What is already safe and tested:
  * Every joint path goes through the RateLimiter (yugam/safety/limits.py) in Robot._send, so no
    joint moves more than 20 deg in any 100 ms window, and the tool stays in the workspace box.
  * BluPeArm checks the cap a second time right before sending (belt and braces). A path that breaks
    it is refused and nothing is sent.
  * DryRunTransport keeps a virtual arm, logs every command (JSON lines) and counts cap breaches,
    so the whole pipeline can be run end to end without the station: yugam blupe-check

How to switch to the live station once the docs are here:
  1. Fill in BluPeRemoteTransport (connect, send_joints, set_gripper, read_state, read_camera).
  2. export BLUPE_URL=...   (and BLUPE_TOKEN=... if they use one; never commit it)
  3. Set BLUPE_WORKSPACE="x0,y0,z0,x1,y1,z1" from their Cartesian bounds (meters, arm base frame).
  4. Check joint names, signs and zero offsets with tiny moves first (JointMap below).
  5. yugam blupe-check --transport remote   then   yugam sort --backend blupe
"""
from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..safety.limits import BLUPE_MAX_STEP_DEG, BLUPE_STEP_WINDOW_S, RateLimiter
from .base import ArmBackend, CameraFrame
from .hardware import CameraCalib, plane_depth
from .spec import ArmSpec


class BluPeNotReady(NotImplementedError):
    """The live BluPe transport is not written yet (we need their API docs)."""


# ------------------------------------------------------------------------------ transports
class BluPeTransport(ABC):
    """The only part that talks to the BluPe runner. Units: joints in degrees in the station's own
    joint order and zero; gripper as 0..1 (0 closed, 1 open)."""

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def send_joints(self, joints_deg: list[float], t: float) -> None:
        """Send one joint target. t is the time (s) since the start of this path."""

    @abstractmethod
    def set_gripper(self, opening: float) -> None: ...

    @abstractmethod
    def read_state(self) -> dict:
        """{"joints_deg": [...], "gripper": 0..1, "ee_xyz": [x, y, z] or None}"""

    def camera_names(self) -> list[str]:
        return []

    def read_camera(self, name: str) -> Optional[np.ndarray]:
        """HxWx3 uint8 RGB, or None."""
        return None

    def close(self) -> None:
        pass


class DryRunTransport(BluPeTransport):
    """No network. A virtual arm that follows every command at once and logs it."""

    def __init__(self, start_deg: list[float], log_path: Optional[str] = None,
                 max_step_deg: float = BLUPE_MAX_STEP_DEG, window_s: float = BLUPE_STEP_WINDOW_S):
        self.q = list(map(float, start_deg))
        self.grip = 1.0
        self.sent: list[dict] = []
        self.log_path = log_path
        self.max_step_deg, self.window_s = max_step_deg, window_s
        self.breaches = 0           # commands that would break the cap (must stay 0)
        self._hist: list[tuple[float, list[float]]] = []
        self._t0 = 0.0

    def connect(self) -> None:
        pass

    def send_joints(self, joints_deg: list[float], t: float) -> None:
        if t == 0.0 and self._hist:   # a new path starts right after the last command
            self._t0 = self._hist[-1][0] + 0.02
        now = self._t0 + t
        self._hist.append((now, list(joints_deg)))
        # largest change against every command in the last window (the station's rule)
        worst = 0.0
        for tp, qp in reversed(self._hist[:-1]):
            if now - tp > self.window_s + 1e-9:
                break
            worst = max(worst, float(np.max(np.abs(np.subtract(joints_deg, qp)))))
        if worst > self.max_step_deg + 1e-6:
            self.breaches += 1
        self.q = list(joints_deg)
        self._log({"t": round(now, 4), "cmd": "joints", "deg": [round(x, 3) for x in joints_deg],
                   "window_max_deg": round(worst, 3)})

    def set_gripper(self, opening: float) -> None:
        self.grip = float(np.clip(opening, 0, 1))
        self._log({"cmd": "gripper", "opening": round(self.grip, 3)})

    def read_state(self) -> dict:
        return {"joints_deg": list(self.q), "gripper": self.grip, "ee_xyz": None}

    def _log(self, row: dict) -> None:
        self.sent.append(row)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(row) + "\n")


class BluPeRemoteTransport(BluPeTransport):
    """The live BluPe runner (blupe-remote-bots, WebSocket / HTTP). NOT WRITTEN YET.

    We need from the organizers before this can be filled in:
      * base URL, and whether commands go over WebSocket or HTTP
      * auth (token header? per team key?)
      * the command message: joint names and order, units (deg or rad), absolute or delta,
        expected send rate, and how the 20 deg / 100 ms cap is checked on their side
      * gripper command and range
      * state message: joints, gripper, end effector pose (frame?), and rate
      * camera stream: format (MJPEG, JPEG over WS, WebRTC?), names, intrinsics, poses
      * how to request a station, start and stop a run, and the emergency stop
    """

    def __init__(self, url: Optional[str] = None, token: Optional[str] = None):
        self.url = url or os.getenv("BLUPE_URL", "")
        self.token = token or os.getenv("BLUPE_TOKEN", "")   # read from env only; never log or commit it
        if not self.url:
            raise BluPeNotReady("BLUPE_URL is not set. Get the runner address from the organizers.")

    def _todo(self, what: str):
        raise BluPeNotReady(f"BluPe {what} is not written yet: fill it in from the BluPe API docs "
                            "(see the list in BluPeRemoteTransport).")

    def connect(self) -> None:
        self._todo("connect")            # TODO(blupe docs)

    def send_joints(self, joints_deg: list[float], t: float) -> None:
        self._todo("send_joints")        # TODO(blupe docs)

    def set_gripper(self, opening: float) -> None:
        self._todo("set_gripper")        # TODO(blupe docs)

    def read_state(self) -> dict:
        self._todo("read_state")         # TODO(blupe docs)

    def read_camera(self, name: str) -> Optional[np.ndarray]:
        self._todo("read_camera")        # TODO(blupe docs)


# ------------------------------------------------------------------------------ the arm
@dataclass
class JointMap:
    """station_deg = sign * deg(q) + offset_deg. Check with tiny moves before anything else."""
    sign: float = 1.0
    offset_deg: float = 0.0


@dataclass
class BluPeConfig:
    transport: str = "dry"                 # "dry" or "remote"
    joint_map: list = field(default_factory=list)   # one JointMap per joint; empty = identity
    send_period_s: float = 0.02            # how often we send a joint target (live)
    max_step_deg: float = BLUPE_MAX_STEP_DEG
    window_s: float = BLUPE_STEP_WINDOW_S
    cameras_json: Optional[str] = None     # intrinsics and poses (same file format as hardware.py)
    log_path: Optional[str] = None         # dry run command log (JSON lines)
    hold_width_m: float = 0.008            # gripper stopped wider than this = probably holding


class BluPeArm(ArmBackend):
    def __init__(self, spec: ArmSpec, transport: Optional[BluPeTransport] = None,
                 config: Optional[BluPeConfig] = None, **kw):
        self.spec = spec
        self.cfg = config or BluPeConfig(**{k: v for k, v in kw.items() if k in BluPeConfig.__annotations__})
        self.jm = self.cfg.joint_map or [JointMap() for _ in range(spec.dof)]
        if len(self.jm) != spec.dof:
            raise ValueError(f"joint_map has {len(self.jm)} entries, the arm has {spec.dof} joints")
        if transport is None:
            if self.cfg.transport == "dry":
                transport = DryRunTransport(self._to_station(spec.home_q()), self.cfg.log_path,
                                            self.cfg.max_step_deg, self.cfg.window_s)
            elif self.cfg.transport == "remote":
                transport = BluPeRemoteTransport()
            else:
                raise ValueError("transport must be dry or remote")
        self.tr = transport
        self.dry = isinstance(transport, DryRunTransport)
        self.tr.connect()
        self._grip_cmd = spec.gripper.max_width if spec.gripper else 0.0
        self.calibs = {c.name: c for c in CameraCalib.load_all(self.cfg.cameras_json)}
        self.refused = 0

    # station degrees <-> Yugam radians
    def _to_station(self, q) -> list[float]:
        return [m.sign * float(np.degrees(qi)) + m.offset_deg for m, qi in zip(self.jm, q)]

    def _from_station(self, deg) -> np.ndarray:
        return np.array([np.radians((d - m.offset_deg) * m.sign) for m, d in zip(self.jm, deg)])

    def get_joints(self) -> np.ndarray:
        return self._from_station(self.tr.read_state()["joints_deg"])

    def follow_joint_path(self, path: np.ndarray, dt: float) -> None:
        path = np.asarray(path, float)
        q0 = self.get_joints()
        lim = RateLimiter(self.cfg.max_step_deg, self.cfg.window_s)
        worst = lim.max_window_deg(path, dt, q0)
        if worst > self.cfg.max_step_deg + 1e-6:     # Robot._send should never let this happen
            self.refused += 1
            raise RuntimeError(f"[blupe] refused: a joint would move {worst:.1f} deg in "
                               f"{self.cfg.window_s * 1000:.0f} ms (cap {self.cfg.max_step_deg}). Nothing sent.")
        t0 = time.monotonic()
        for i, q in enumerate(path):
            self.tr.send_joints(self._to_station(q), i * dt)
            if not self.dry:
                time.sleep(max(0.0, t0 + (i + 1) * dt - time.monotonic()))

    def set_gripper(self, width: float) -> float:
        gmax = self.spec.gripper.max_width if self.spec.gripper else 0.08
        self._grip_cmd = float(np.clip(width, 0, gmax))
        self.tr.set_gripper(self._grip_cmd / gmax)
        if not self.dry:
            time.sleep(0.6)
        return self.gripper_width()

    def gripper_width(self) -> float:
        gmax = self.spec.gripper.max_width if self.spec.gripper else 0.08
        return float(self.tr.read_state().get("gripper", 0.0)) * gmax

    def holding(self) -> Optional[str]:
        if self.dry:
            return None
        # asked to close, but the fingers stopped open: something is between them
        if self._grip_cmd < self.cfg.hold_width_m and self.gripper_width() > self.cfg.hold_width_m:
            return "object"
        return None

    def ee_xyz(self) -> Optional[list]:
        """End effector position as the station reports it (frame per their docs), if it does."""
        return self.tr.read_state().get("ee_xyz")

    def camera_names(self) -> list[str]:
        return list(self.tr.camera_names())

    def read_camera(self, name: str) -> CameraFrame:
        rgb = self.tr.read_camera(name)
        if rgb is None:
            raise NotImplementedError(f"camera {name} gave no image")
        c = self.calibs.get(name)
        if c is None:
            raise NotImplementedError(f"no calibration for camera {name} (pass cameras_json)")
        K, T = np.array(c.K, float), np.array(c.T_world_cam, float)
        h, w = rgb.shape[:2]
        return CameraFrame(name, rgb, plane_depth(K, T, h, w).astype(np.float32), K, T)

    def close(self) -> None:
        self.tr.close()


def dry_run_check(arm: str = "so101", log_path: Optional[str] = None) -> dict:
    """Drive the BluPe dry run end to end: a few moves, a gripper cycle and the park, all through
    the same Robot, safety guard and rate limiter that a live run uses. Returns a short report."""
    from ..harness import make_safety
    from .arm import Robot
    from .spec import load_arm
    spec = load_arm(arm)
    be = BluPeArm(spec, config=BluPeConfig(transport="dry", log_path=log_path))
    rb = Robot(be, make_safety("blupe"))
    p = rb.state()["tool_pos_m"]
    targets = [(p[0] + 0.03, p[1] + 0.03, p[2] - 0.03), (p[0] + 0.03, p[1] - 0.03, p[2] - 0.03)]
    moves = []
    for t in targets:
        r = rb.move_to(t)
        moves.append({"target": [round(x, 3) for x in t], "ok": r.ok, "message": r.message})
    rb.open_gripper()
    rb.close_gripper()
    park = rb.park()
    tr: DryRunTransport = be.tr   # type: ignore[assignment]
    worst = max((row.get("window_max_deg", 0.0) for row in tr.sent if row["cmd"] == "joints"), default=0.0)
    return {"arm": arm, "moves": moves, "park_ok": park.ok, "commands_sent": len(tr.sent),
            "worst_deg_per_100ms": round(worst, 2), "cap_deg": be.cfg.max_step_deg,
            "cap_breaches": tr.breaches, "log": log_path}
