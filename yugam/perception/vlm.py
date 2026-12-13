"""VLM perception through Nebius (or any OpenAI compatible vision model).

* point(): "where is the X?" -> pixel -> 3D point using the depth image
* describe(): free text scene description or a yes/no check
* check(): ask a yes / no question about the image (used to verify a task)

Pixel answers are checked: they must land inside the image, and the 3D
point must land on the table area, otherwise we report "not found".
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..llm.client import NebiusClient, extract_json
from ..robot.base import CameraFrame


class VLMPerception:
    def __init__(self, client: NebiusClient, model: Optional[str] = None):
        self.client = client
        self.model = model

    def point(self, frame: CameraFrame, description: str) -> dict:
        h, w = frame.rgb.shape[:2]
        prompt = (
            f"You are the eyes of a robot arm. The image is {w} pixels wide and {h} pixels tall. "
            f"Find: \"{description}\". Reply with JSON only, like "
            '{"found": true, "x": 312, "y": 188, "label": "short name", "confidence": 0.8}. '
            "x and y are pixel coordinates of the center of the object (x to the right, y down, origin top left). "
            'If it is not visible reply {"found": false}.'
        )
        text = self.client.ask_image(frame.rgb, prompt, model=self.model, json_mode=True)
        obj = extract_json(text) or {}
        if not obj.get("found"):
            return {"found": False, "raw": text[:300]}
        x, y = obj.get("x"), obj.get("y")
        if x is None and isinstance(obj.get("point"), (list, tuple)) and len(obj["point"]) == 2:
            x, y = obj["point"]
        try:
            x, y = float(x), float(y)
        except (TypeError, ValueError):
            return {"found": False, "error": "model gave no usable point", "raw": text[:300]}
        # some models answer in a 0..1000 normalized grid; detect and rescale
        if (x > w or y > h) and x <= 1000 and y <= 1000:
            x, y = x / 1000 * w, y / 1000 * h
        if not (0 <= x < w and 0 <= y < h):
            return {"found": False, "error": f"point ({x:.0f}, {y:.0f}) is outside the image"}
        return point_to_3d(frame, x, y, obj.get("label", description), obj.get("confidence"))

    def describe(self, frame: CameraFrame, question: str = "") -> str:
        prompt = ("You are the eyes of a robot arm working on a table. "
                  + (question or "List the objects on the table with color, shape and rough position "
                                 "(left/right/near/far from the robot base). Be short."))
        return self.client.ask_image(frame.rgb, prompt, model=self.model, max_tokens=500)

    def check(self, frame: CameraFrame, statement: str, truth: Optional[bool] = None,
              around=None) -> dict:
        """Yes / no judgement of a statement about the image. around = a world point to zoom in on.
        truth is ignored here (only the offline stand in uses it)."""
        rgb = crop_around(frame, around) if around is not None else frame.rgb
        prompt = (f"Look at the image and judge this statement: \"{statement}\". "
                  'Reply JSON only: {"true": true or false, "confidence": 0..1, "reason": "short"}')
        text = self.client.ask_image(rgb, prompt, model=self.model, json_mode=True)
        obj = extract_json(text) or {}
        val = obj.get("true")
        if isinstance(val, str):
            val = val.strip().lower() in ("true", "yes")
        return {"true": bool(val), "confidence": obj.get("confidence"),
                "reason": str(obj.get("reason", text[:200]))[:200], "by": self.model}

    @property
    def label(self) -> str:
        return f"nebius:{self.model}"


def point_to_3d(frame: CameraFrame, x: float, y: float, label: str, confidence=None) -> dict:
    """A 2D point that a vision model marked on the image -> 3D point, using the depth image.
    This is the "point sub-goal" idea: the model only marks a pixel, depth gives the 3D target."""
    p = frame.deproject(x, y)
    out = {"found": True, "pixel": [round(x, 1), round(y, 1)], "label": label,
           "confidence": confidence, "camera": frame.name}
    if p is not None:
        out["surface_pos"] = [round(float(v), 4) for v in p]
        # assume the object rests on the table (z = 0): center is half the height
        out["center_pos"] = [round(float(p[0]), 4), round(float(p[1]), 4), round(float(max(p[2], 0.0)) / 2, 4)]
    return out


_NEAR = ("closest", "nearest", "next to", "near")
_FAR = ("farthest", "furthest")


def pick_by_description(description: str, objects: dict) -> Optional[str]:
    """Offline stand in for "which object does this text mean?", from sim truth.
    Understands colors, "cube" or "tray", and "closest to / farthest from <other object>"."""
    d = description.lower().replace("_", " ")
    ref = None
    for word in _NEAR + _FAR:
        if word in d:
            head, _, tail = d.partition(word)
            ref = next((n for n in objects if n.split("_")[0] in tail), None)
            d = head
            break
    cands = [n for n in objects if ("tray" in d) == ("tray" in n) and n != ref]
    colored = [n for n in cands if n.split("_")[0] in d]
    cands = colored or cands
    if not cands:
        return None
    if ref is not None:
        r = np.asarray(objects[ref][:2])
        dist = {n: float(np.linalg.norm(np.asarray(objects[n][:2]) - r)) for n in cands}
        far = any(w in description.lower() for w in _FAR)
        return (max if far else min)(dist, key=dist.get)
    return cands[0] if len(cands) == 1 else None


def parse_reasoner_answer(text: str) -> dict:
    """Read a yes / no answer from a reasoning model.
    Cosmos answers like: <think> ... </think> <answer> yes </answer>. Some servers drop the tags,
    or give JSON inside the answer. Returns {"true": bool or None, "reason": str}."""
    import re
    text = text or ""
    think = re.search(r"<think>(.*?)</think>", text, re.S)
    ans = re.search(r"<answer>(.*?)(?:</answer>|$)", text, re.S)
    body = (ans.group(1) if ans else re.sub(r"<think>.*?</think>", "", text, flags=re.S)).strip()
    obj = extract_json(body)
    val = None
    if obj and "true" in obj:
        val = obj["true"]
        if isinstance(val, str):
            val = val.strip().lower() in ("true", "yes")
    else:
        first = re.findall(r"[a-z]+", body.lower())[:3]
        if any(w in ("yes", "true") for w in first):
            val = True
        elif any(w in ("no", "false") for w in first):
            val = False
    reason = (obj or {}).get("reason") or (think.group(1).strip() if think else body)
    return {"true": val, "reason": " ".join(str(reason).split())[:200]}


class CosmosVLM(VLMPerception):
    """NVIDIA Cosmos 3 Reasoner as the vision model (optional; Nemotron on Nebius stays the default).

    It talks to any OpenAI compatible endpoint:
    * NVIDIA's hosted API (COSMOS_API_KEY or NVIDIA_API_KEY), or
    * your own server on a Nebius GPU (NIM container or vLLM), with COSMOS_BASE_URL.
    It is a reasoning model, so it thinks first and then answers yes or no."""

    def __init__(self, settings):
        import dataclasses
        from ..llm.client import NebiusClient
        if not settings.cosmos_base_url:
            raise RuntimeError("Cosmos is not set up. Put COSMOS_BASE_URL (your own server) or "
                               "NVIDIA_API_KEY (NVIDIA hosted API) in .env, or use --vision mock.")
        s = dataclasses.replace(settings, base_url=settings.cosmos_base_url,
                                api_key=settings.cosmos_api_key or "not-used")
        super().__init__(NebiusClient(s, model=settings.cosmos_model), settings.cosmos_model)

    def check(self, frame: CameraFrame, statement: str, truth: Optional[bool] = None,
              around=None) -> dict:
        rgb = crop_around(frame, around) if around is not None else frame.rgb
        prompt = (f"This is a camera picture from a robot work cell. Is this statement true: \"{statement}\"? "
                  "Answer the question in the following format: <think>\nyour reasoning\n</think>\n\n"
                  "<answer>\nyes or no\n</answer>.")
        text = self.client.ask_image(rgb, prompt, model=self.model, max_tokens=1500)
        a = parse_reasoner_answer(text)
        return {"true": bool(a["true"]), "confidence": None if a["true"] is None else 0.8,
                "reason": a["reason"] or "no answer", "by": self.label}

    @property
    def label(self) -> str:
        return f"cosmos:{self.model}"


def crop_around(frame: CameraFrame, point, half: int = 140) -> np.ndarray:
    """Zoom the image around a world point (helps a vision model look at the right spot)."""
    from PIL import Image
    h, w = frame.rgb.shape[:2]
    try:
        u, v = frame.project(point)
    except Exception:  # noqa: BLE001
        return frame.rgb
    if not (np.isfinite(u) and np.isfinite(v)):
        return frame.rgb
    u0, v0 = int(np.clip(u - half, 0, max(w - 2 * half, 0))), int(np.clip(v - half, 0, max(h - 2 * half, 0)))
    crop = frame.rgb[v0:v0 + 2 * half, u0:u0 + 2 * half]
    return np.asarray(Image.fromarray(crop).resize((512, 512)))


class MockVLM:
    """Offline stand in for the vision model, so every vision step runs without a key.
    It answers from the simulator's true object positions (the caller passes truth), so it is
    always right. Use it to test the flow; use VLMPerception with a real model for the demo."""

    model = "offline-stand-in"
    label = "offline stand in (sim truth)"

    def __init__(self, truth_fn=None):
        self.truth_fn = truth_fn          # () -> {name: xyz} from the sim, for describe()

    def check(self, frame: CameraFrame, statement: str, truth: Optional[bool] = None, around=None) -> dict:
        if truth is None:
            return {"true": False, "confidence": 0.0, "reason": "offline stand in cannot judge this", "by": self.label}
        return {"true": bool(truth), "confidence": 0.9,
                "reason": ("looks right" if truth else "does not look right") + " (sim truth)", "by": self.label}

    def describe(self, frame: CameraFrame, question: str = "") -> str:
        if not self.truth_fn:
            return "offline stand in: no scene data"
        objs = self.truth_fn()
        return "offline stand in sees: " + ", ".join(
            f"{n} at ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})" for n, p in objs.items() if "tray" not in n)

    def point(self, frame: CameraFrame, description: str) -> dict:
        """Marks the pixel of the object the text means (found from sim truth), then uses the same
        depth step as the real model, so the pixel -> 3D path is tested offline."""
        if not self.truth_fn:
            return {"found": False, "error": "offline stand in has no scene data"}
        objs = self.truth_fn()
        name = pick_by_description(description, objs)
        if name is None:
            return {"found": False, "error": f"offline stand in cannot tell which object '{description}' means"}
        u, v = frame.project(objs[name])
        h, w = frame.rgb.shape[:2]
        if not (0 <= u < w and 0 <= v < h):
            return {"found": False, "error": f"{name} is not in this camera view"}
        out = point_to_3d(frame, float(u), float(v), name, 0.9)
        out["by"] = self.label
        return out
