"""Skills: small, tested building blocks the agent calls as tools.

look -> locate -> pick -> place -> verify

Every skill returns a plain dict (JSON friendly) with "ok" and a short
"message", so an LLM can read the result and decide what to do next.
Verification uses perception, not the LLM's own claim of success.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..perception.detector import HUES, Detection, detect_objects, draw_detections, fuse_views, object_points
from ..robot.arm import DOWN, Robot
from ..runlog import RunLog

APPROACH_H = 0.10   # hover height above an object before going down
LIFT_H = 0.15       # carry height
TABLE_Z = 0.0



RELATION_WORDS = ("closest", "nearest", "next to", "near ", "farthest", "furthest", "left of", "right of",
                  "between", "biggest", "smallest")

class Skills:
    def __init__(self, robot: Robot, log: Optional[RunLog] = None, vlm=None, default_camera: str = "overhead"):
        self.robot = robot
        self.log = log or RunLog(enabled=False, quiet=True)
        self.vlm = vlm                      # VLMPerception or None
        self.camera = default_camera
        self.objects: dict[str, Detection] = {}   # objects seen in the latest look
        self.memory: dict[str, Detection] = {}    # last known pose of every object ever seen
        self.shared_memory = None           # Memory shared by all arms, set by the harness
        self.extra_points: dict[str, list[float]] = {}  # named points found by the VLM
        self._held_height: Optional[float] = None
        # small arms (SO-101 class) cannot lift high with the gripper pointing down: carry lower
        small = sum(float(abs(j.origin_xyz[2])) for j in robot.spec.joints) < 0.5
        self.approach_h = 0.06 if small else APPROACH_H
        self.lift_h = 0.07 if small else LIFT_H

    # ------------------------------------------------------------ perception
    def _cam(self, camera: Optional[str]) -> str:
        cams = self.robot.backend.camera_names()
        if not cams:
            raise RuntimeError("this robot has no camera")
        return camera if camera in cams else (self.camera if self.camera in cams else cams[0])

    def clear_view(self) -> None:
        """Move the arm out of the camera view (to home) if it is over the table."""
        if self.robot.kin.to_base(self.robot.kin.tcp(self.robot.joints()))[0] > 0.17:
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
                "note": "positions are in the world frame (x forward from arm base, y left, z up), meters; z is height above the table"}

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

        # "the cube closest to the blue tray" names another object, but means a cube: let the
        # vision model mark it (point sub-goal) instead of matching the name inside the text
        relational = any(w in description.lower() for w in RELATION_WORDS)

        def match(d):
            if relational:
                return False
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
    def _set_grip(self, grip: str) -> Optional[str]:
        if grip not in ("normal", "firm"):
            return f"grip must be normal or firm, not {grip!r}"
        if hasattr(self.robot.backend, "firm_grip"):
            self.robot.backend.firm_grip = grip == "firm"
        return None

    def pick(self, object_name: str, grip: str = "normal") -> dict:
        err = self._set_grip(grip)
        if err:
            return {"ok": False, "message": err}
        try:
            out = self._pick(object_name)
        finally:
            self._set_grip("normal")
        out["grip"] = grip
        return out

    def _pick(self, object_name: str) -> dict:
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
        for label, fn in (("hover", lambda: rb.move_to(grasp + [0, 0, self.approach_h])),
                          ("descend", lambda: rb.move_linear(grasp))):
            r = fn()
            steps.append({label: r.to_dict()})
            if not r.ok:
                return {"ok": False, "message": f"pick failed at {label}: {r.message}", "reasons": r.reasons,
                        "steps": steps}
        g = rb.close_gripper()
        lift = rb.move_linear(grasp + [0, 0, self.lift_h])
        if not lift.ok and rb.backend.holding():
            # straight up was refused (reach or safety): a shorter lift is enough to carry the part
            lift = rb.move_linear(grasp + [0, 0, self.lift_h / 2])
        steps.append({"lift": lift.to_dict()})
        held = rb.backend.holding()
        ok = bool(held) and lift.ok
        if ok:
            msg = f"picked {held}"
        elif held:
            msg = f"holding {held} but the lift failed: {lift.message}"
        else:
            msg = "grasp failed: gripper is empty after lifting"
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
        for label, fn in (("carry", lambda: rb.move_to(goal + [0, 0, self.approach_h])),
                          ("lower", lambda: rb.move_linear(goal))):
            r = fn()
            steps.append({label: r.to_dict()})
            if not r.ok:
                return {"ok": False, "message": f"place failed at {label}: {r.message}", "reasons": r.reasons,
                        "steps": steps, "still_holding": rb.backend.holding()}
        rb.open_gripper()
        up = rb.move_linear(goal + [0, 0, self.approach_h])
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
            gt = self.robot.backend.ground_truth_objects()
            truth = None
            if object_name in gt and tname in gt:
                truth = bool(np.linalg.norm(gt[object_name][:2] - gt[tname][:2]) <= tol)
            res["vision_opinion"] = self._vision_check(
                f"The {object_name.replace('_', ' ')} is on the {str(tname).replace('_', ' ')}", truth,
                around=tpos)
        self.log.event("verify", object=object_name, target=str(target), result=res)
        return res

    # ------------------------------------------------------------ multi view + handover
    def locate_3d(self, object_name: str, cameras: Optional[list[str]] = None) -> dict:
        """Find an object anywhere (also in the air, in another gripper) by fusing several cameras."""
        color = next((c for c in HUES if object_name.lower().startswith(c)), None)
        if color is None:
            return {"ok": False, "message": f"locate_3d works with colored objects; got '{object_name}'"}
        cams = cameras or [c for c in self.robot.backend.camera_names() if c != "wrist"]
        sets = [object_points(self.robot.backend.read_camera(c), color) for c in cams]
        r = fuse_views(sets)
        self.log.event("locate_3d", object=object_name, cameras=cams, result=r)
        if not r["found"]:
            return {"ok": False, "message": f"no camera can see {object_name}"}
        return {"ok": True, "name": object_name, "position_m": [round(x, 4) for x in r["center"]],
                "size_m": [round(x, 3) for x in r["size"]], "seen_by_cameras": r["views"]}

    def present(self, point: Optional[list[float]] = None) -> dict:
        """Hold the grasped object still at a handover point, gripper down, fingers along world y."""
        rb = self.robot
        held = rb.backend.holding()
        if not held:
            return {"ok": False, "message": "nothing in the gripper to present"}
        p = np.asarray(point if point is not None else self.handover_point, float)
        r = rb.move_to(p + [0, 0, 0.05], approach=DOWN, finger_axis=[0, 1, 0])
        if r.ok:
            r = rb.move_linear(p, approach=DOWN, finger_axis=[0, 1, 0])
        if not r.ok:
            return {"ok": False, "message": f"cannot reach handover point: {r.message}", "reasons": r.reasons}
        seen = self.locate_3d(held)
        return {"ok": True, "message": f"holding {held} still at the handover point", "object": held,
                "tool_pos_m": [round(x, 4) for x in rb.kin.tcp(rb.joints())],
                "object_seen_at_m": seen.get("position_m")}

    def receive(self, object_name: str, grip: str = "normal") -> dict:
        """Take an object that another arm is holding: find it with the cameras, come in from the
        side with fingers vertical, and close."""
        err = self._set_grip(grip)
        if err:
            return {"ok": False, "message": err}
        try:
            out = self._receive(object_name)
        finally:
            self._set_grip("normal")
        out["grip"] = grip
        return out

    def _receive(self, object_name: str) -> dict:
        rb = self.robot
        if rb.backend.holding():
            return {"ok": False, "message": f"already holding {rb.backend.holding()}"}
        seen = self.locate_3d(object_name)
        if not seen.get("ok"):
            return seen
        p = np.asarray(seen["position_m"], float)
        base = rb.kin.base_T[:3, 3]
        app = p - base
        app[2] = 0.0
        app = app / (np.linalg.norm(app) + 1e-9)
        rb.open_gripper()
        r = rb.move_to(p - app * 0.10, approach=app, finger_axis=[0, 0, 1])
        if r.ok:
            r = rb.move_linear(p, approach=app, finger_axis=[0, 0, 1], step=0.015, speed=0.4)
        if not r.ok:
            return {"ok": False, "message": f"cannot reach the object: {r.message}", "reasons": r.reasons,
                    "object_seen_at_m": seen["position_m"]}
        g = rb.close_gripper()
        held = rb.backend.holding()
        return {"ok": bool(held), "message": f"grasped {held}" if held else "closed on nothing",
                "holding": held, "object_seen_at_m": seen["position_m"], "gripper_width_m": g.get("width_m")}

    def release_and_retreat(self, distance: float = 0.10) -> dict:
        """Open the gripper and back away along the approach direction."""
        rb = self.robot
        before = rb.backend.holding()
        rb.open_gripper()
        T = rb.kin.fk(rb.joints())
        back = T[:3, 3] - T[:3, 2] * distance
        back[2] = max(back[2], T[2, 3])
        r = rb.move_linear(back, approach=T[:3, 2], speed=0.5)
        if not r.ok:
            r = rb.home()
        return {"ok": True, "message": f"released {before or 'nothing'} and moved back", "moved_back": r.ok}

    def cube_in_gripper(self, object_name: str, other_robot) -> dict:
        """Camera check, not finger width: is the object between the fingers of other_robot?
        The fixed cameras find the object center; we put it in the other arm's tool frame and
        check it sits between the fingertips and the fingers are closed to about its size."""
        seen = self.locate_3d(object_name)
        if not seen.get("ok"):
            return {"ok": True, "in_gripper": False, "message": seen.get("message")}
        T = other_robot.kin.fk(other_robot.joints())
        p = np.linalg.inv(T) @ np.append(np.asarray(seen["position_m"], float), 1.0)
        width = other_robot.backend.gripper_width()
        size = float(min(seen["size_m"])) if seen.get("size_m") else 0.04
        between = abs(p[0]) < 0.025 and abs(p[1]) < width / 2 + 0.01 and abs(p[2]) < 0.03
        closed_on_it = 0.5 * size < width < 1.5 * size + 0.01
        geometry_ok = bool(between and closed_on_it)
        ok = geometry_ok
        vision = None
        if self.vlm is not None and geometry_ok:
            # second, independent look by the vision model before anyone lets go
            gt = self.robot.backend.ground_truth_objects()
            truth = None
            if object_name in gt:
                truth = bool(np.linalg.norm(gt[object_name] - T[:3, 3]) < 0.03
                             and other_robot.backend.holding() == object_name)
            side = self._side_in_image(other_robot.kin.base_T[:3, 3])
            vision = self._vision_check(
                f"The {object_name.replace('_', ' ')} is held between the fingers of the robot gripper that "
                f"comes from the {side} side of the image", truth, around=seen["position_m"])
            if "error" not in vision:
                ok = ok and bool(vision.get("true"))
        out = {"ok": True, "in_gripper": ok,
                "message": (f"camera sees {object_name} between {other_robot.spec.name}'s fingers" if ok else
                            f"camera does NOT see {object_name} held by {other_robot.spec.name}"),
                "offset_in_their_gripper_m": [round(float(x), 3) for x in p[:3]],
                "their_finger_gap_m": round(width, 3), "camera_geometry_ok": geometry_ok}
        if vision is not None:
            out["vision_check"] = vision
            if geometry_ok and not ok:
                out["message"] = f"geometry looks fine but the vision model does NOT confirm {object_name} is held"
            elif ok:
                out["message"] = (f"cameras and vision model both see {object_name} between "
                                  f"{other_robot.spec.name}'s fingers")
        self.log.event("grip_check", **out)
        return out

    def _side_in_image(self, p_world, camera: str = "front") -> str:
        try:
            f = self.robot.backend.read_camera(camera)
            u, _ = f.project(p_world)
            return "left" if u < f.rgb.shape[1] / 2 else "right"
        except Exception:  # noqa: BLE001
            return "other"

    def _vision_check(self, statement: str, truth=None, camera: str = "front", around=None) -> dict:
        """Ask the vision model (or its offline stand in) a yes / no question about a camera image."""
        try:
            cams = self.robot.backend.camera_names()
            frame = self.robot.backend.read_camera(camera if camera in cams else self._cam(None))
            r = self.vlm.check(frame, statement, truth=truth, around=around)
        except Exception as e:  # noqa: BLE001
            r = {"error": f"vision model failed: {str(e)[:160]}"}
        r["question"] = statement
        self.log.event("vision_check", **r)
        return r

    def diagnose(self, object_name: str) -> dict:
        """After a failure: where is the object now? Uses all cameras, then asks the vision model."""
        rb = self.robot
        if rb.backend.holding() == object_name:
            return {"ok": True, "where": "in my gripper", "advice": "carry on with the next step",
                    "message": f"{object_name} is in my gripper"}
        r = self.look()
        found = next((o for o in r.get("objects", []) if o["name"] == object_name), None)
        out = {"ok": True}
        if found:
            out.update(where="on the table" if found["position_m"][2] < 0.05 else "on something",
                       position_m=found["position_m"],
                       advice=f"pick {object_name} again from where it is now, then retry")
        else:
            s3 = self.locate_3d(object_name)
            if s3.get("ok"):
                out.update(where="in the air (probably in another gripper)", position_m=s3["position_m"],
                           advice="ask the other arm what it is doing")
            else:
                out.update(where="not visible", advice="look with another camera or stop and report")
        if self.vlm is not None:
            try:
                frame = rb.backend.read_camera(self._cam(None))
                out["vision_says"] = self.vlm.describe(
                    frame, f"A robot just failed a task with the {object_name.replace('_', ' ')}. Where is it now "
                           f"and what likely went wrong? Two short sentences.")[:400]
            except Exception as e:  # noqa: BLE001
                out["vision_says"] = f"vision model failed: {str(e)[:160]}"
        mem = self.shared_memory
        if mem is not None:
            out["memory_says"] = mem.where_was(object_name).get("message")
        out["message"] = f"{object_name} is {out['where']}"
        self.log.event("diagnose", object=object_name, result=out)
        return out

    handover_point = (0.375, 0.0, 0.22)
