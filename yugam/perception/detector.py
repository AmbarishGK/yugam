"""Fast offline perception: color segmentation + depth -> 3D object list.

No model, no network. Good for the sim and for real tabletop scenes with
bright colored objects. For anything else use the VLM tools in vlm.py.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

from ..robot.base import CameraFrame

try:
    from scipy import ndimage as _ndi
except Exception:  # scipy is optional
    _ndi = None

# hue ranges in degrees
HUES = {
    "red": [(0, 12), (345, 360)],
    "orange": [(18, 38)],
    "yellow": [(45, 70)],
    "green": [(90, 160)],
    "blue": [(205, 245)],
    "purple": [(265, 310)],
}


@dataclass
class Detection:
    name: str            # e.g. "red_cube" or "blue_tray"
    color: str
    kind: str            # "cube" (raised object) or "tray" (flat area)
    pixel: tuple[float, float]
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1
    area_px: int
    top_pos: Optional[list[float]]   # 3D point on the visible top surface (world, m)
    center_pos: Optional[list[float]]  # estimate of object center (world, m)
    height_m: Optional[float]
    camera: str
    size_m: Optional[list[float]] = None  # x / y extent of the top surface


    def to_dict(self) -> dict:
        d = asdict(self)
        d["pixel"] = [round(x, 1) for x in self.pixel]
        for k in ("top_pos", "center_pos"):
            if d[k] is not None:
                d[k] = [round(x, 4) for x in d[k]]
        if d["height_m"] is not None:
            d["height_m"] = round(d["height_m"], 4)
        if d["size_m"] is not None:
            d["size_m"] = [round(x, 3) for x in d["size_m"]]
        return d


def rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = rgb.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx = x.max(-1)
    mn = x.min(-1)
    d = mx - mn + 1e-6
    h = np.zeros_like(mx)
    h = np.where(mx == r, (60 * ((g - b) / d)) % 360, h)
    h = np.where(mx == g, 60 * ((b - r) / d) + 120, h)
    h = np.where(mx == b, 60 * ((r - g) / d) + 240, h)
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-6), 0)
    return h, s, mx


def color_mask(rgb: np.ndarray, color: str, min_sat=0.45, min_val=0.2) -> np.ndarray:
    h, s, v = rgb_to_hsv(rgb)
    m = np.zeros(h.shape, bool)
    for lo, hi in HUES[color]:
        m |= (h >= lo) & (h < hi)
    return m & (s > min_sat) & (v > min_val)


def _components(mask: np.ndarray, min_area: int):
    if _ndi is not None:
        lab, n = _ndi.label(mask)
        for i in range(1, n + 1):
            comp = lab == i
            if comp.sum() >= min_area:
                yield comp
    elif mask.sum() >= min_area:
        yield mask


def detect_objects(frame: CameraFrame, colors=None, min_area: int = 60, table_z: float = 0.0,
                   flat_below: float = 0.012) -> list[Detection]:
    """Find colored blobs, lift them to 3D with depth, and label them cube or tray."""
    out: list[Detection] = []
    for color in colors or HUES.keys():
        mask = color_mask(frame.rgb, color)
        for comp in _components(mask, min_area):
            ys, xs = np.nonzero(comp)
            u, v = float(xs.mean()), float(ys.mean())
            top = center = None
            height = None
            size = None
            if frame.depth is not None:
                # lift every mask pixel to 3D, keep the top surface
                d = frame.depth[ys, xs]
                good = np.isfinite(d) & (d > 0)
                if good.any():
                    pts = _deproject_many(frame, xs[good], ys[good], d[good])
                    zt = np.percentile(pts[:, 2], 80)
                    topmask = pts[:, 2] > zt - 0.006
                    top = pts[topmask].mean(0)
                    tp = pts[topmask][:, :2]
                    size = (np.percentile(tp, 97, 0) - np.percentile(tp, 3, 0)).tolist()
                    height = float(top[2] - table_z)
                    center = top.copy()
                    center[2] = table_z + height / 2
            kind = "tray" if height is not None and height < flat_below else "cube"
            if kind == "tray" and top is not None:
                # a flat bin can be partly hidden by a part lying on it, so use the
                # middle of its outer edges, not the mean of the pixels we still see
                lo, hi = np.percentile(tp, 3, 0), np.percentile(tp, 97, 0)
                center[:2] = top[:2] = (lo + hi) / 2
            out.append(Detection(f"{color}_{kind}", color, kind, (u, v),
                                 (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())), int(comp.sum()),
                                 None if top is None else top.tolist(),
                                 None if center is None else center.tolist(), height, frame.name, size))
    out = _merge_trays(out)
    # make names unique if a color appears twice
    seen: dict[str, int] = {}
    for d in out:
        seen[d.name] = seen.get(d.name, 0) + 1
        if seen[d.name] > 1:
            d.name = f"{d.name}_{seen[d.name]}"
    return out


def _merge_trays(dets: list[Detection], near: float = 0.04) -> list[Detection]:
    """Join pieces of one flat bin that an object on top split into two blobs."""
    keep: list[Detection] = []
    for d in dets:
        mate = None
        if d.kind == "tray" and d.top_pos is not None and d.size_m is not None:
            for k in keep:
                if k.kind != "tray" or k.color != d.color or k.top_pos is None or k.size_m is None:
                    continue
                gap = [abs(a - b) - (sa + sb) / 2 for a, b, sa, sb in
                       zip(d.top_pos[:2], k.top_pos[:2], d.size_m, k.size_m)]
                if max(gap) < near:
                    mate = k
                    break
        if mate is None:
            keep.append(d)
            continue
        lo = [min(a - sa / 2, b - sb / 2) for a, b, sa, sb in zip(d.top_pos[:2], mate.top_pos[:2], d.size_m, mate.size_m)]
        hi = [max(a + sa / 2, b + sb / 2) for a, b, sa, sb in zip(d.top_pos[:2], mate.top_pos[:2], d.size_m, mate.size_m)]
        mid = [(a + b) / 2 for a, b in zip(lo, hi)]
        mate.top_pos = [mid[0], mid[1], mate.top_pos[2]]
        if mate.center_pos is not None:
            mate.center_pos = [mid[0], mid[1], mate.center_pos[2]]
        mate.size_m = [b - a for a, b in zip(lo, hi)]
        mate.area_px += d.area_px
        b1, b2 = mate.bbox, d.bbox
        mate.bbox = (min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3]))
    return keep


def _deproject_many(frame: CameraFrame, us, vs, ds) -> np.ndarray:
    x = (us - frame.K[0, 2]) / frame.K[0, 0] * ds
    y = (vs - frame.K[1, 2]) / frame.K[1, 1] * ds
    P = np.stack([x, y, ds, np.ones_like(ds)], 0)
    return (frame.T_world_cam @ P)[:3].T


def draw_detections(rgb: np.ndarray, dets: list[Detection]) -> np.ndarray:
    """Return a copy with boxes and labels (uses Pillow)."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(rgb)
    dr = ImageDraw.Draw(im)
    for d in dets:
        dr.rectangle(d.bbox, outline=(255, 255, 255), width=2)
        dr.text((d.bbox[0], max(d.bbox[1] - 12, 0)), d.name, fill=(255, 255, 255))
    return np.asarray(im)


def object_points(frame: CameraFrame, color: str, min_area: int = 30, largest_only: bool = True) -> np.ndarray:
    """3D points (world) of the pixels of one color blob. Empty array if not seen."""
    if frame.depth is None:
        return np.zeros((0, 3))
    mask = color_mask(frame.rgb, color)
    comps = list(_components(mask, min_area))
    if not comps:
        return np.zeros((0, 3))
    comp = max(comps, key=lambda c: c.sum()) if largest_only else np.any(comps, axis=0)
    ys, xs = np.nonzero(comp)
    d = frame.depth[ys, xs]
    good = np.isfinite(d) & (d > 0)
    P = _deproject_many(frame, xs[good], ys[good], d[good])
    return _drop_outliers(P)


def _drop_outliers(P: np.ndarray, keep_within: float = 0.06) -> np.ndarray:
    """Edge pixels can take the depth of what is behind the object. Keep points near the median."""
    if len(P) < 5:
        return P
    med = np.median(P, axis=0)
    keep = np.linalg.norm(P - med, axis=1) < keep_within
    return P[keep] if keep.sum() >= 5 else P


def fuse_views(point_sets: list[np.ndarray]) -> dict:
    """Combine points of one object seen from several cameras.
    Each camera sees different faces, so the box around all points is close to the real object."""
    pts = [p for p in point_sets if len(p)]
    if not pts:
        return {"found": False}
    P = np.vstack(pts)
    lo, hi = np.percentile(P, 2, 0), np.percentile(P, 98, 0)
    return {"found": True, "center": ((lo + hi) / 2).tolist(), "size": (hi - lo).tolist(),
            "views": len(pts), "n_points": int(len(P))}
