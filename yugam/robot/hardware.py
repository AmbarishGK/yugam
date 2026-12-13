"""Real hardware backends. NOT TESTED ON REAL ROBOTS YET. Read this before you plug anything in.

Both backends implement the same ArmBackend API as the sim, so the agent,
skills and safety guard work unchanged. The safety guard still checks every
command before it reaches the robot.

LeRobotSO101
    SO-100 / SO-101 follower arm through the LeRobot library.
    Starts in DRY RUN mode: it prints the commands it would send and keeps a
    virtual joint state. Pass live=True (CLI: --live) to really move the arm.
    Joint angles in Yugam are radians with the arm model's zero; LeRobot
    reports degrees with its calibration zero. joint_map, sign and offset_deg
    convert between them. Check them with small moves first.

ROS2Arm
    Any arm with a ros2_control JointTrajectoryController. Reads
    /joint_states and sends trajectory_msgs/JointTrajectory. Needs rclpy
    (source your ROS 2 install first).

Cameras on real robots: give each camera its intrinsics K and its pose
T_world_cam (OpenCV convention). A camera without depth is handled by
intersecting each pixel ray with the table plane (z = 0), which is good for
objects lying on the table.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .base import ArmBackend, CameraFrame
from .spec import ArmSpec


# --------------------------------------------------------------------------- cameras
@dataclass
class CameraCalib:
    name: str
    K: list                      # 3x3
    T_world_cam: list            # 4x4, OpenCV convention (x right, y down, z forward)
    source: object = 0           # OpenCV index or path, used only by the OpenCV reader
    width: int = 640
    height: int = 480

    @staticmethod
    def load_all(path: Optional[str]) -> list["CameraCalib"]:
        if not path:
            return []
        data = json.loads(Path(path).read_text())
        return [CameraCalib(**c) for c in data.get("cameras", [])]


def plane_depth(K: np.ndarray, T_world_cam: np.ndarray, h: int, w: int, plane_z: float = 0.0) -> np.ndarray:
    """Depth image you would get if everything was the table plane z = plane_z."""
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    R, t = T_world_cam[:3, :3], T_world_cam[:3, 3]
    dz = rays @ R[2]                       # world z change per unit depth
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (plane_z - t[2]) / dz
    d[(d <= 0) | ~np.isfinite(d)] = np.nan
    return d.astype(np.float32)


class OpenCVCameras:
    """Reads plain USB cameras with OpenCV (pip install opencv-python)."""

    def __init__(self, calibs: list[CameraCalib]):
        import cv2  # noqa: F401  (fail early with a clear error)
        self.calibs = {c.name: c for c in calibs}
        self.caps = {}

    def names(self) -> list[str]:
        return list(self.calibs)

    def read(self, name: str) -> CameraFrame:
        import cv2
        c = self.calibs[name]
        if name not in self.caps:
            cap = cv2.VideoCapture(c.source)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, c.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c.height)
            self.caps[name] = cap
        ok, bgr = self.caps[name].read()
        if not ok:
            raise RuntimeError(f"camera {name} gave no image")
        rgb = bgr[:, :, ::-1].copy()
        K, T = np.asarray(c.K, float), np.asarray(c.T_world_cam, float)
        return CameraFrame(name, rgb, plane_depth(K, T, *rgb.shape[:2]), K, T)

    def close(self):
        for cap in self.caps.values():
            cap.release()


# --------------------------------------------------------------------------- SO-101
SO101_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


@dataclass
class JointMap:
    """How one Yugam joint maps to a LeRobot motor: lerobot_deg = sign * deg(q) + offset_deg."""
    motor: str
    sign: float = 1.0
    offset_deg: float = 0.0


@dataclass
class SO101Config:
    port: str = "/dev/ttyACM0"
    robot_id: str = "yugam_follower"
    joint_map: list = field(default_factory=lambda: [JointMap(m) for m in SO101_JOINTS])
    gripper_motor: str = "gripper"
    gripper_open_pct: float = 60.0     # LeRobot gripper reading when fully open (0..100)
    gripper_closed_pct: float = 0.0
    cameras_json: Optional[str] = None
    max_step_deg: float = 8.0          # extra hardware limit: biggest change per command


class LeRobotSO101(ArmBackend):
    def __init__(self, spec: ArmSpec, live: bool = False, config: Optional[SO101Config] = None, **kw):
        self.spec = spec
        self.cfg = config or SO101Config(**{k: v for k, v in kw.items() if k in SO101Config.__annotations__})
        if len(self.cfg.joint_map) != spec.dof:
            raise ValueError(f"joint_map has {len(self.cfg.joint_map)} entries, arm has {spec.dof} joints. "
                             "Load the SO-101 URDF (5 joints) or give your own joint_map.")
        self.live = live
        self.robot = None
        self._q = spec.home_q().astype(float)
        self._grip = spec.gripper.max_width if spec.gripper else 0.0
        calibs = CameraCalib.load_all(self.cfg.cameras_json)
        self.cams = OpenCVCameras(calibs) if calibs else None
        if live:
            self._connect()
        else:
            print("[so101] DRY RUN: no commands go to the arm. Use live=True / --live to move it.")

    def _connect(self):
        try:
            from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
        except ImportError as e:
            raise ImportError("LeRobot is not installed or its API changed. Try: pip install 'lerobot[feetech]'. "
                              f"Original error: {e}") from e
        self.robot = SO101Follower(SO101FollowerConfig(port=self.cfg.port, id=self.cfg.robot_id))
        self.robot.connect()
        self._q = self._read_q()

    # LeRobot degrees <-> Yugam radians
    def _to_motor(self, q) -> dict:
        return {f"{m.motor}.pos": m.sign * float(np.degrees(qi)) + m.offset_deg for m, qi in zip(self.cfg.joint_map, q)}

    def _read_q(self) -> np.ndarray:
        obs = self.robot.get_observation()
        return np.array([np.radians((obs[f"{m.motor}.pos"] - m.offset_deg) * m.sign) for m in self.cfg.joint_map])

    def get_joints(self) -> np.ndarray:
        if self.robot is not None:
            self._q = self._read_q()
        return self._q.copy()

    def follow_joint_path(self, path: np.ndarray, dt: float) -> None:
        last = self.get_joints()
        for q in np.asarray(path):
            step = np.degrees(np.max(np.abs(q - last)))
            if step > self.cfg.max_step_deg:
                raise RuntimeError(f"[so101] refused: one command step is {step:.1f} deg "
                                   f"(limit {self.cfg.max_step_deg}). Path is too fast.")
            if self.robot is not None:
                self.robot.send_action(self._to_motor(q))
                time.sleep(dt)
            last = q
        if self.robot is None:
            print(f"[so101 dry run] would move to {np.round(np.degrees(last), 1).tolist()} deg")
            self._q = np.asarray(last, float).copy()

    def _width_to_pct(self, width: float) -> float:
        gmax = self.spec.gripper.max_width if self.spec.gripper else 0.08
        f = float(np.clip(width / gmax, 0, 1))
        return self.cfg.gripper_closed_pct + f * (self.cfg.gripper_open_pct - self.cfg.gripper_closed_pct)

    def set_gripper(self, width: float) -> float:
        if self.robot is not None:
            self.robot.send_action({**self._to_motor(self.get_joints()),
                                    f"{self.cfg.gripper_motor}.pos": self._width_to_pct(width)})
            time.sleep(0.8)
        else:
            print(f"[so101 dry run] would set gripper to {width * 100:.1f} cm")
            self._grip = width
        return self.gripper_width()

    def gripper_width(self) -> float:
        if self.robot is None:
            return self._grip
        pct = self.robot.get_observation()[f"{self.cfg.gripper_motor}.pos"]
        gmax = self.spec.gripper.max_width if self.spec.gripper else 0.08
        span = (self.cfg.gripper_open_pct - self.cfg.gripper_closed_pct) or 1.0
        return float(np.clip((pct - self.cfg.gripper_closed_pct) / span, 0, 1) * gmax)

    def holding(self) -> Optional[str]:
        # A real gripper that stopped well before closed is probably holding something.
        if self.robot is None:
            return None
        return "object" if self.gripper_width() > 0.008 else None

    def camera_names(self) -> list[str]:
        return self.cams.names() if self.cams else []

    def read_camera(self, name: str) -> CameraFrame:
        if not self.cams:
            raise NotImplementedError("no cameras configured (pass cameras_json)")
        return self.cams.read(name)

    def close(self) -> None:
        if self.cams:
            self.cams.close()
        if self.robot is not None:
            self.robot.disconnect()


# --------------------------------------------------------------------------- ROS 2
class ROS2Arm(ArmBackend):
    """ros2_control arm. Untested. Gripper and cameras are left as simple hooks."""

    def __init__(self, spec: ArmSpec, controller: str = "/joint_trajectory_controller",
                 joint_states: str = "/joint_states", node_name: str = "yugam", cameras_json: Optional[str] = None,
                 **_):
        try:
            import rclpy
            from sensor_msgs.msg import JointState
            from trajectory_msgs.msg import JointTrajectory
        except ImportError as e:
            raise ImportError("rclpy not found. Source your ROS 2 setup (for example "
                              "source /opt/ros/jazzy/setup.bash) before running Yugam.") from e
        self.spec = spec
        if not rclpy.ok():
            rclpy.init()
        self.rclpy = rclpy
        self.node = rclpy.create_node(node_name)
        self._q = None
        self._grip = spec.gripper.max_width if spec.gripper else 0.0
        self._JT = JointTrajectory

        def on_js(msg):
            idx = {n: i for i, n in enumerate(msg.name)}
            if all(n in idx for n in spec.joint_names):
                self._q = np.array([msg.position[idx[n]] for n in spec.joint_names])
        self.node.create_subscription(JointState, joint_states, on_js, 10)
        self.pub = self.node.create_publisher(JointTrajectory, f"{controller}/joint_trajectory", 10)
        t0 = time.time()
        while self._q is None and time.time() - t0 < 5.0:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        if self._q is None:
            raise RuntimeError(f"no {joint_states} message with joints {spec.joint_names} within 5 s")
        calibs = CameraCalib.load_all(cameras_json)
        self.cams = OpenCVCameras(calibs) if calibs else None

    def get_joints(self) -> np.ndarray:
        self.rclpy.spin_once(self.node, timeout_sec=0.0)
        return self._q.copy()

    def follow_joint_path(self, path: np.ndarray, dt: float) -> None:
        from builtin_interfaces.msg import Duration
        from trajectory_msgs.msg import JointTrajectoryPoint
        msg = self._JT()
        msg.joint_names = list(self.spec.joint_names)
        stride = max(int(0.1 / dt), 1)              # one point every ~0.1 s is enough for the controller
        rows = list(np.asarray(path)[::stride]) + [np.asarray(path)[-1]]
        for i, q in enumerate(rows, 1):
            t = i * stride * dt
            p = JointTrajectoryPoint()
            p.positions = [float(x) for x in q]
            p.time_from_start = Duration(sec=int(t), nanosec=int((t % 1) * 1e9))
            msg.points.append(p)
        self.pub.publish(msg)
        t_end = time.time() + len(path) * dt + 0.5
        while time.time() < t_end:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)

    def set_gripper(self, width: float) -> float:
        # Hook: publish to your gripper controller here (GripperCommand action or a topic).
        print(f"[ros2] gripper hook not wired: wanted {width * 100:.1f} cm")
        self._grip = width
        return width

    def gripper_width(self) -> float:
        return self._grip

    def camera_names(self) -> list[str]:
        return self.cams.names() if self.cams else []

    def read_camera(self, name: str) -> CameraFrame:
        if not self.cams:
            raise NotImplementedError("no cameras configured (pass cameras_json)")
        return self.cams.read(name)

    def close(self) -> None:
        if self.cams:
            self.cams.close()
        self.node.destroy_node()
