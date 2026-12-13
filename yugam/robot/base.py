"""Backend interface. Sim and real hardware implement the same small API,
so the agent, skills and safety code never care which one is running.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .spec import ArmSpec


@dataclass
class CameraFrame:
    name: str
    rgb: np.ndarray                 # HxWx3 uint8
    depth: Optional[np.ndarray]     # HxW float32 meters (None if no depth camera)
    K: np.ndarray                   # 3x3 intrinsics
    T_world_cam: np.ndarray         # 4x4, OpenCV convention: x right, y down, z forward

    def deproject(self, u: float, v: float, depth: Optional[float] = None) -> Optional[np.ndarray]:
        """Pixel (u, v) + depth -> 3D point in the world frame."""
        if depth is None:
            if self.depth is None:
                return None
            h, w = self.depth.shape
            ui, vi = int(np.clip(round(u), 0, w - 1)), int(np.clip(round(v), 0, h - 1))
            patch = self.depth[max(vi - 2, 0):vi + 3, max(ui - 2, 0):ui + 3]
            patch = patch[np.isfinite(patch) & (patch > 0)]
            if patch.size == 0:
                return None
            depth = float(np.median(patch))
        x = (u - self.K[0, 2]) / self.K[0, 0] * depth
        y = (v - self.K[1, 2]) / self.K[1, 1] * depth
        p = self.T_world_cam @ np.array([x, y, depth, 1.0])
        return p[:3]

    def project(self, p_world) -> tuple[float, float]:
        T = np.linalg.inv(self.T_world_cam)
        pc = T @ np.append(np.asarray(p_world, float), 1.0)
        return (self.K[0, 0] * pc[0] / pc[2] + self.K[0, 2], self.K[1, 1] * pc[1] / pc[2] + self.K[1, 2])


class ArmBackend(ABC):
    """Minimal hardware or sim interface."""

    spec: ArmSpec

    @abstractmethod
    def get_joints(self) -> np.ndarray: ...

    @abstractmethod
    def follow_joint_path(self, path: np.ndarray, dt: float) -> None:
        """Execute a dense joint path (K x dof), one row every dt seconds."""

    @abstractmethod
    def set_gripper(self, width: float) -> float:
        """Command gripper gap in meters. Returns the measured gap."""

    @abstractmethod
    def gripper_width(self) -> float: ...

    def holding(self) -> Optional[str]:
        """Name of the held object if the backend can tell, else None."""
        return None

    def camera_names(self) -> list[str]:
        return []

    def read_camera(self, name: str) -> CameraFrame:
        raise NotImplementedError("this backend has no cameras")

    def close(self) -> None:
        pass

    # sim only extras (real backends may leave these alone)
    def ground_truth_objects(self) -> dict:
        return {}
