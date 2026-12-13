"""Demo video for judges: two camera views plus the arms' reasoning and messages, side by side.

    +--------------------------------------------------------------+
    | Yugam  two arms hand over a cube          planner / vision    |
    +--------------------------------------+-----------------------+
    |                                      |  overhead camera      |
    |   front camera (big)                 +-----------------------+
    |                                      |  what the arms think, |
    |                                      |  do and say           |
    +--------------------------------------+-----------------------+
    | A: present          B: receive                 safety blocks  |
    +--------------------------------------------------------------+

Writes MP4 (needs imageio-ffmpeg, installed with Yugam) or a GIF if MP4 is not possible.
"""
from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
TOP, BOTTOM = 56, 56
MAIN_W = 800
SIDE_W = W - MAIN_W
SIDE_H = 360

BG = (24, 26, 32)
PANEL = (34, 37, 46)
TEXT = (230, 232, 236)
DIM = (150, 155, 165)
GOOD = (110, 215, 140)
BAD = (255, 110, 110)
MSG = (255, 214, 102)
MEM = (140, 200, 255)
ARM_COLORS = [(100, 170, 255), (255, 160, 80), (200, 140, 255), (120, 220, 220)]


def _font(size: int):
    for name in ("DejaVuSans.ttf", "Arial.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:  # noqa: BLE001
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # old Pillow
        return ImageFont.load_default()


def _short_args(args_text: str) -> str:
    try:
        a = json.loads(args_text)
    except Exception:  # noqa: BLE001
        return args_text[:40]
    parts = []
    for k, v in a.items():
        if k in ("data",):
            continue
        if k == "text":
            continue
        parts.append(str(v) if not isinstance(v, (list, dict)) else json.dumps(v)[:30])
    return " ".join(parts)[:48]


def parse_caption(text: str) -> Optional[tuple[str, str, tuple, str]]:
    """Turn one console line into (who, what, color, kind) for the panel. None = not shown."""
    t = text.strip()
    m = re.match(r"\[msg (\w+) -> (\w+)\] (.*)", t)
    if m:
        return (f"{m.group(1)} > {m.group(2)}", f'"{m.group(3)}"', MSG, "msg")
    m = re.match(r"\[(\w+)\] \[tool\] (\w+)\((.*)\)$", t, re.S)
    if m:
        who, name, args = m.groups()
        if name in ("send_message",):
            return None   # the message line itself is shown
        if name == "finish":
            try:
                a = json.loads(args)
                return (who, f"finish: {'success' if a.get('success') else 'not done'}", TEXT, "tool")
            except Exception:  # noqa: BLE001
                pass
        return (who, f"{name} {_short_args(args)}".strip(), TEXT, "tool")
    m = re.match(r"\[(\w+)\]\s+-> (.*)", t, re.S)
    if m:
        who, body = m.groups()
        try:
            r = json.loads(body)
        except Exception:  # noqa: BLE001
            return None
        if "from" in r and "text" in r:
            return None
        ok = r.get("success", r.get("ok"))
        msg = r.get("message") or ("ok" if ok else "")
        if r.get("objects"):
            msg = "sees " + ", ".join(o.split("@")[0] for o in r["objects"])
        if not msg or msg in ("task closed", "sent to A", "sent to B") or msg.startswith("sent to"):
            return None
        return (who, ("   ok: " if ok else "   FAILED: ") + str(msg)[:80], GOOD if ok else BAD, "result")
    m = re.match(r"\[(\w+)\] \[think\] (.*)", t, re.S)
    if m:
        return (m.group(1), m.group(2)[:90], DIM, "think")
    if t.startswith("[team done]"):
        return ("team", t[len("[team done] "):][:80], GOOD if "success=True" in t else BAD, "done")
    return None


class DemoVideo:
    def __init__(self, title: str, subtitle: str, arms: list[str],
                 memory_title: str = "Shared memory (what the arms remember)"):
        self.title, self.subtitle = title, subtitle
        self.memory_title = memory_title
        self.arm_color = {a: ARM_COLORS[i % len(ARM_COLORS)] for i, a in enumerate(arms)}
        self.f_title, self.f_sub, self.f_txt, self.f_small = _font(24), _font(15), _font(15), _font(13)

    def _who_color(self, who: str):
        return self.arm_color.get(who.split(" ")[0], DIM)

    def frame(self, main: np.ndarray, side: Optional[np.ndarray], lines: list, status: dict,
              banner: Optional[tuple[str, tuple]] = None, memory: Optional[list] = None) -> np.ndarray:
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        # top bar
        d.text((20, 14), self.title, font=self.f_title, fill=TEXT)
        sw = d.textlength(self.subtitle, font=self.f_sub)
        d.text((W - sw - 20, 20), self.subtitle, font=self.f_sub, fill=DIM)
        # cameras
        img.paste(Image.fromarray(main).resize((MAIN_W, H - TOP - BOTTOM)), (0, TOP))
        d.rectangle([8, TOP + 8, 130, TOP + 30], fill=(0, 0, 0))
        d.text((14, TOP + 11), "front camera", font=self.f_small, fill=TEXT)
        if side is not None:
            img.paste(Image.fromarray(side).resize((SIDE_W, SIDE_H - 50)), (MAIN_W, TOP))
            d.rectangle([MAIN_W + 8, TOP + 8, MAIN_W + 150, TOP + 30], fill=(0, 0, 0))
            d.text((MAIN_W + 14, TOP + 11), "overhead camera", font=self.f_small, fill=TEXT)
        # shared memory box, bottom left of the front camera
        if memory:
            bh = 30 + 19 * len(memory)
            y0 = H - BOTTOM - bh - 10
            box = Image.new("RGBA", (500, bh), (10, 12, 16, 200))
            img.paste(box, (10, y0), box)
            d.text((22, y0 + 7), self.memory_title, font=self.f_small, fill=MEM)
            for i, line in enumerate(memory):
                d.text((22, y0 + 27 + 19 * i), line[:62], font=self.f_txt, fill=TEXT)
        # reasoning and messages panel
        py = TOP + SIDE_H - 50
        d.rectangle([MAIN_W, py, W, H - BOTTOM], fill=PANEL)
        d.text((MAIN_W + 14, py + 8), "What the arms think, do and say", font=self.f_small, fill=DIM)
        y = py + 30
        rows = []
        for who, what, color, _ in lines:
            wrapped = textwrap.wrap(what, 46) or [""]
            for i, part in enumerate(wrapped):
                rows.append((who if i == 0 else "", part, color))
        max_rows = (H - BOTTOM - y - 6) // 19
        for who, what, color in rows[-max_rows:]:
            if who:
                d.text((MAIN_W + 14, y), who, font=self.f_txt, fill=self._who_color(who))
            d.text((MAIN_W + 70, y), what, font=self.f_txt, fill=color)
            y += 19
        # bottom status bar
        x = 20
        for arm, step in status.items():
            d.ellipse([x, H - 36, x + 14, H - 22], fill=self.arm_color.get(arm, DIM))
            label = f"{arm}: {step}"
            d.text((x + 22, H - 39), label, font=self.f_sub, fill=TEXT)
            x += int(d.textlength(label, font=self.f_sub)) + 60
        if banner:
            text, color = banner
            tw = d.textlength(text, font=self.f_title)
            bx0 = (MAIN_W - tw) / 2 - 24
            d.rectangle([bx0, TOP + 40, bx0 + tw + 48, TOP + 100], fill=(0, 0, 0), outline=color, width=3)
            d.text((bx0 + 24, TOP + 54), text, font=self.f_title, fill=color)
        return np.asarray(img)


def compose(frames_main: list, frames_side: Optional[list], captions: list, out_path: str, *,
            title: str, subtitle: str, arms: list[str], result_text: str = "", success: Optional[bool] = None,
            fps: float = 18.0, hold_s: float = 3.0, memory_track: Optional[list] = None,
            memory_title: Optional[str] = None) -> str:
    """Build the demo video. captions = [(frame_index, console line)] from RunLog.
    memory_track = [(frame_index, lines)] from Memory.timeline, shown as an overlay."""
    if not frames_main:
        raise ValueError("no frames were recorded (record must be on)")
    dv = DemoVideo(title, subtitle, arms, **({"memory_title": memory_title} if memory_title else {}))
    parsed = [(i, parse_caption(t)) for i, t in captions]
    parsed = [(i, p) for i, p in parsed if p]
    status = {a: "starting" for a in arms}
    out = []
    j = 0
    shown: list = []
    n = len(frames_main)
    mem_track = list(memory_track or [])
    mi, mem_now = 0, None
    for k in range(n):
        while mi < len(mem_track) and mem_track[mi][0] <= k:
            mem_now = mem_track[mi][1]
            mi += 1
        while j < len(parsed) and parsed[j][0] <= k:
            item = parsed[j][1]
            shown.append(item)
            who, what, _, kind = item
            if who in status and kind == "tool":
                status[who] = what.split(" ")[0].rstrip(":")
            j += 1
        side = frames_side[k] if frames_side and k < len(frames_side) else None
        out.append(dv.frame(frames_main[k], side, shown, status, memory=mem_now))
    while j < len(parsed):          # anything logged after the last frame
        shown.append(parsed[j][1])
        j += 1
    banner = None
    if result_text:
        banner = (result_text, GOOD if success else BAD if success is False else DIM)
    last_side = frames_side[-1] if frames_side else None
    if mem_track:
        mem_now = mem_track[-1][1]
    end = dv.frame(frames_main[-1], last_side, shown, {a: "done" for a in arms}, banner, memory=mem_now)
    out += [end] * int(hold_s * fps)
    return write_video(out, out_path, fps)


def write_video(frames: list, out_path: str, fps: float = 18.0) -> str:
    p = Path(out_path)
    try:
        import imageio.v2 as iio
        with iio.get_writer(str(p.with_suffix(".mp4")), fps=fps, codec="libx264", quality=7,
                            macro_block_size=16, ffmpeg_log_level="error") as w:
            for f in frames:
                w.append_data(f)
        return str(p.with_suffix(".mp4"))
    except Exception as e:  # noqa: BLE001  no ffmpeg: fall back to a smaller GIF
        print(f"[video] MP4 not possible ({str(e)[:120]}), writing a GIF instead")
        step = max(1, len(frames) // 300)
        ims = [Image.fromarray(f).resize((W // 2, H // 2)) for f in frames[::step]]
        g = p.with_suffix(".gif")
        ims[0].save(g, save_all=True, append_images=ims[1:], duration=int(1000 * step / fps), loop=0)
        return str(g)
