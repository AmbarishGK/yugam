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
        p = frame.deproject(x, y)
        out = {"found": True, "pixel": [round(x, 1), round(y, 1)], "label": obj.get("label", description),
               "confidence": obj.get("confidence"), "camera": frame.name}
        if p is not None:
            out["surface_pos"] = [round(float(v), 4) for v in p]
            # assume the object rests on the table (z = 0): center is half the height
            out["center_pos"] = [round(float(p[0]), 4), round(float(p[1]), 4), round(float(max(p[2], 0.0)) / 2, 4)]
        return out

    def describe(self, frame: CameraFrame, question: str = "") -> str:
        prompt = ("You are the eyes of a robot arm working on a table. "
                  + (question or "List the objects on the table with color, shape and rough position "
                                 "(left/right/near/far from the robot base). Be short."))
        return self.client.ask_image(frame.rgb, prompt, model=self.model, max_tokens=500)

    def check(self, frame: CameraFrame, statement: str) -> dict:
        prompt = (f"Look at the image and judge this statement: \"{statement}\". "
                  'Reply JSON only: {"true": true or false, "confidence": 0..1, "reason": "short"}')
        text = self.client.ask_image(frame.rgb, prompt, model=self.model, json_mode=True)
        obj = extract_json(text) or {}
        return {"true": bool(obj.get("true")), "confidence": obj.get("confidence"),
                "reason": obj.get("reason", text[:200])}
