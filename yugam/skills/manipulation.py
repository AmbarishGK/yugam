"""Skills: small, tested building blocks the agent calls as tools.

look -> locate -> pick -> place -> verify

Every skill returns a plain dict (JSON friendly) with "ok" and a short
"message", so an LLM can read the result and decide what to do next.
Verification uses perception, not the LLM's own claim of success.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..perception.detector import Detection, detect_objects, draw_detections
from ..robot.arm import DOWN, Robot
from ..runlog import RunLog

APPROACH_H = 0.10   # hover height above an object before going down
LIFT_H = 0.15       # carry height
TABLE_Z = 0.0


class Skills:
    def __init__(self, robot: Robot, log: Optional[RunLog] = None, vlm=None, default_camera: str = "overhead"):
        self.robot = robot
        self.log = log or RunLog(enabled=False, quiet=True)
        self.vlm = vlm                      # VLMPerception or None
        self.camera = default_camera
        self.objects: dict[str, Detection] = {}   # objects seen in the latest look
        self.memory: dict[str, Detection] = {}    # last known pose of every object ever seen
        self.extra_points: dict[str, list[float]] = {}  # named points found by the VLM
        self._held_height: Optional[float] = None

    # ------------------------------------------------------------ perception
    def _cam(self, camera: Optional[str]) -> str:
        cams = self.robot.backend.camera_names()
        if not cams:
            raise RuntimeError("this robot has no camera")
        return camera if camera in cams else (self.camera if self.camera in cams else cams[0])

    def clear_view(self) -> None:
        """Move the arm out of the camera view (to home) if it is over the table."""
        if self.robot.kin.tcp(self.robot.joints())[0] > 0.17:
            self.robot.home()

    def look(self, camera: Optional[str] = None, clear_view: bool = True) -> dict:
        cam = self._cam(camera)
        if clear_view and cam != "wrist":
            self.clear_view()
        frame = self.robot.backend.read_camera(cam)
        dets = detect_objects(frame, table_z=TABLE_Z)
        self.objects = {d.name: d for d in dets}
        self.memory.update(self.objects)
        hidden = [n for n in self.memory if n not in self.objects]
        img = self.log.image(draw_detections(frame.rgb, dets), f"look_{cam}")
        self.log.event("look", camera=cam, objects=[d.to_dict() for d in dets], image=img)
        return {"ok": True, "camera": cam,
                "objects": [{"name": d.name, "kind": d.kind, "color": d.color,
                             "position_m": [round(x, 3) for x in (d.center_pos or [])],
                             "size_m": d.size_m, "height_m": d.height_m and round(d.height_m, 3)} for d in dets],
                "not_visible_now": hidden,
                "note": "positions are in the robot base frame, meters; z is height above the table"}

    def describe_scene(self, question: str = "", camera: Optional[str] = None) -> dict:
        cam = self._cam(camera)
        frame = self.robot.backend.read_camera(cam)
        if self.vlm is None:
            seen = self.look(cam)["objects"]
            return {"ok": True, "source": "color detector (no VLM configured)",
                    "description": "; ".join(f"{o['name']} at {o['position_m']}" for o in seen) or "nothing found"}
        text = self.vlm.describe(frame, question)
        self.log.image(frame.rgb, f"describe_{cam}")
        return {"ok": True, "source": "vlm", "description": text}

    def locate(self, description: str, camera: Optional[str] = None) -> dict:
        """Find one object. Known names / colors use the detector; anything else uses the VLM."""
        key = description.strip().lower().replace(" ", "_")
        seen = self.look(camera)

        def match(d):
            return key == d.name or key in d.name or d.name in key or (key.split("_")[0] == d.color and d.kind in key)
        for d in self.objects.values():
            if match(d):
                return {"ok": True, "name": d.name, "position_m": [round(x, 4) for x in d.center_pos],
                        "source": "color detector"}
        for d in self.memory.values():  # hidden now (e.g. under another object): last known pose
            if match(d):
                return {"ok": True, "name": d.name, "position_m": [round(x, 4) for x in d.center_pos],
                        "source": "memory (not visible now, maybe covered)"}
        if self.vlm is not None:
            frame = self.robot.backend.read_camera(self._cam(camera))
            r = self.vlm.point(frame, description)
            self.log.event("vlm_point", query=description, result=r)
            if r.get("found") and r.get("center_pos"):
                self.extra_points[key] = r["center_pos"]
                return {"ok": True, "name": key, "position_m": r["center_pos"], "source": "vlm", "pixel": r["pixel"]}
            return {"ok": False, "message": f"VLM could not find '{description}'", "detail": r}
        return {"ok": False, "message": f"no object matching '{description}'",
                "visible": [o["name"] for o in seen["objects"]]}

    def _position_of(self, target) -> tuple[Optional[np.ndarray], Optional[Detection], str]:
        if isinstance(target, str) and target.strip().startswith("["):
            try:
                target = [float(x) for x in target.strip("[] ").split(",")]
            except ValueError:
                pass
        if isinstance(target, (list, tuple)) and len(target) == 3:
            return np.asarray(target, float), None, "xyz"
        name = str(target)
        r = self.locate(name)
        if not r.get("ok"):
            return None, None, r.get("message", "not found")
        det = self.objects.get(r["name"]) or self.memory.get(r["name"])
        return np.asarray(r["position_m"], float), det, r["name"]

    # ------------------------------------------------------------ motion skills
    def pick(self, object_name: str) -> dict:
        rb = self.robot
        if rb.spec.gripper is None:
            return {"ok": False, "message": "this arm has no gripper"}
        if rb.backend.holding():
            return {"ok": False, "message": f"already holding {rb.backend.holding()}; place it first"}
        pos, det, name = self._position_of(object_name)
        if pos is None:
            return {"ok": False, "message": f"cannot find '{object_name}': {name}"}
        if det is not None and det.kind == "tray":
            return {"ok": False, "message": f"{name} is a flat tray, it cannot be picked"}
        top_z = det.top_pos[2] if det and det.top_pos else 2 * pos[2]
        height = det.height_m if det and det.height_m else top_z
        self._held_height = float(min(height, 0.25)) if det and det.kind == "cube" and det.height_m \
            and top_z - height < 0.01 else None  # height only known if it stood on the table
        if det and det.size_m and self._held_height is None:
            self._held_height = float(max(det.size_m))
        grasp = pos.copy()
        # grip 2 cm below the top (or at half height for small things)
        grasp[2] = max(top_z - min(height * 0.5, 0.02), TABLE_Z + 0.012)
        steps = []
        rb.open_gripper()
        for label, fn in (("hover", lambda: rb.move_to(grasp + [0, 0, APPROACH_H])),
                          ("descend", lambda: rb.move_linear(grasp))):
            r = fn()
            steps.append({label: r.to_dict()})
            if not r.ok:
                return {"ok": False, "message": f"pick failed at {label}: {r.message}", "reasons": r.reasons,
                        "steps": steps}
        g = rb.close_gripper()
        lift = rb.move_linear(grasp + [0, 0, LIFT_H])
        steps.append({"lift": lift.to_dict()})
        held = rb.backend.holding()
        ok = bool(held) and lift.ok
        msg = f"picked {held}" if ok else "grasp failed: gripper is empty after lifting"
        return {"ok": ok, "message": msg, "holding": held, "gripper_width_m": g.get("width_m"), "target": name}

    def place(self, target, drop_height: float = 0.01) -> dict:
        """Place the held object on a tray / on another object / at [x, y, z]."""
        rb = self.robot
        held = rb.backend.holding()
        pos, det, name = self._position_of(target)
        if pos is None:
            return {"ok": False, "message": f"cannot find place target '{target}': {name}"}
        held_h = self._held_height or 0.04  # measured at pick time
        if det is not None:
            surface = det.top_pos[2] if det.top_pos else TABLE_Z + (det.height_m or 0.0)
        else:
            surface = pos[2]
        goal = np.array([pos[0], pos[1], surface + held_h / 2 + drop_height])
        steps = []
        for label, fn in (("carry", lambda: rb.move_to(goal + [0, 0, APPROACH_H])),
                          ("lower", lambda: rb.move_linear(goal))):
            r = fn()
            steps.append({label: r.to_dict()})
            if not r.ok:
                return {"ok": False, "message": f"place failed at {label}: {r.message}", "reasons": r.reasons,
                        "steps": steps, "still_holding": rb.backend.holding()}
        rb.open_gripper()
        up = rb.move_linear(goal + [0, 0, APPROACH_H])
        return {"ok": up.ok, "message": f"released {held or 'nothing (gripper was empty)'} at {name}",
                "was_holding": held, "target": name}

    def move_to(self, x: float, y: float, z: float, top_down: bool = True, linear: bool = False) -> dict:
        approach = DOWN if top_down else None
        fn = self.robot.move_linear if linear else self.robot.move_to
        return fn([x, y, z], approach=approach).to_dict()

    def move_joints(self, joints_deg: list[float]) -> dict:
        return self.robot.move_joints(np.radians(np.asarray(joints_deg, float))).to_dict()

    def home(self) -> dict:
        return self.robot.home().to_dict()

    # ------------------------------------------------------------ verification
    def verify(self, object_name: str, target, tolerance_m: Optional[float] = None) -> dict:
        """Check with the camera (not the LLM) that object_name now sits at / on target."""
        if self.robot.backend.holding() == object_name:
            return {"ok": True, "success": False, "message": f"{object_name} is still in the gripper"}
        self.look()
        obj = self.objects.get(object_name)
        if obj is None:
            # name may be loose ("red cube")
            r = self.locate(object_name)
            obj = self.objects.get(r.get("name", "")) if r.get("ok") else None
        if obj is None or obj.center_pos is None:
            return {"ok": True, "success": False, "message": f"cannot see {object_name} any more"}
        tpos, tdet, tname = self._position_of(target)
        if tpos is None:
            return {"ok": False, "message": f"cannot find target {target}"}
        op = np.asarray(obj.center_pos)
        if tdet is not None and tdet.kind == "tray" and tdet.size_m:
            tol = tolerance_m or (min(tdet.size_m) / 2)
        else:
            tol = tolerance_m or 0.03
        dxy = float(np.linalg.norm(op[:2] - tpos[:2]))
        on_top = True
        if tdet is not None and tdet.kind == "cube" and obj.top_pos and tdet.top_pos:
            # stacking: the object's top must be well above the target's top
            on_top = obj.top_pos[2] > tdet.top_pos[2] + 0.5 * (obj.size_m[0] if obj.size_m else 0.04)
        success = dxy <= tol and on_top
        msg = (f"{object_name} is {dxy * 100:.1f} cm from the center of {tname} (allowed {tol * 100:.1f} cm)"
               + ("" if on_top else ", but it is not on top"))
        res = {"ok": True, "success": success, "message": msg, "object_pos_m": [round(x, 4) for x in op]}
        if self.vlm is not None:
            try:
                frame = self.robot.backend.read_camera(self._cam(None))
                res["vlm_opinion"] = self.vlm.check(frame, f"The {object_name.replace('_', ' ')} is on the "
                                                           f"{str(tname).replace('_', ' ')}")
            except Exception as e:  # noqa: BLE001
                res["vlm_opinion"] = {"error": str(e)[:200]}
        self.log.event("verify", object=object_name, target=str(target), result=res)
        return res
