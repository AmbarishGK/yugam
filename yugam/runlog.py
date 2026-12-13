"""Run logging: every LLM turn, tool call, safety verdict and image goes to runs/<id>/.

runs/<id>/events.jsonl   one JSON event per line
runs/<id>/images/        camera snapshots with detections drawn
runs/<id>/video.gif      the run, from the recording camera (sim)
runs/<id>/summary.json   task, result, counts, timing
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


class RunLog:
    def __init__(self, root: str = "runs", task: str = "", enabled: bool = True, quiet: bool = False):
        self.enabled = enabled
        self.quiet = quiet
        self.t0 = time.time()
        slug = re.sub(r"[^a-z0-9]+", "-", task.lower()).strip("-")[:40] or "run"
        self.dir = Path(root) / f"{time.strftime('%Y%m%d-%H%M%S')}-{slug}"
        self.n_images = 0
        self.frame_clock = None             # set by the sim: () -> number of video frames so far
        self.captions: list[tuple[int, str]] = []   # (frame index, text) for the demo video
        if enabled:
            (self.dir / "images").mkdir(parents=True, exist_ok=True)
            self._f = open(self.dir / "events.jsonl", "a")
        else:
            self._f = None

    def event(self, kind: str, **data):
        rec = {"t": round(time.time() - self.t0, 3), "kind": kind, **_clean(data)}
        if self._f:
            self._f.write(json.dumps(rec) + "\n")
            self._f.flush()
        return rec

    def say(self, text: str):
        if self.frame_clock is not None:
            self.captions.append((self.frame_clock(), text))
        if not self.quiet:
            print(text, flush=True)

    def image(self, rgb: np.ndarray, name: str) -> Optional[str]:
        if not self.enabled:
            return None
        from PIL import Image
        self.n_images += 1
        p = self.dir / "images" / f"{self.n_images:03d}_{name}.png"
        Image.fromarray(rgb).save(p)
        return str(p)

    def video(self, frames: list[np.ndarray], fps: int = 12) -> Optional[str]:
        if not self.enabled or not frames:
            return None
        from PIL import Image
        # keep the gif small: at most ~400 frames
        step = max(1, len(frames) // 400)
        ims = [Image.fromarray(f) for f in frames[::step]]
        p = self.dir / "video.gif"
        ims[0].save(p, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0)
        return str(p)

    def summary(self, **data):
        data = _clean(data)
        data["wall_time_s"] = round(time.time() - self.t0, 2)
        if self.enabled:
            (self.dir / "summary.json").write_text(json.dumps(data, indent=2))
        return data

    def close(self):
        if self._f:
            self._f.close()
            self._f = None
