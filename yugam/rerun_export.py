"""Optional: save a run as a Rerun recording (.rrd) to scrub through in the Rerun viewer.

    pip install -e ".[viewer]"        # adds rerun-sdk
    yugam handover --rerun            # writes runs/<run>/run.rrd
    rerun runs/<run>/run.rrd          # opens the viewer

The recording has both camera views, what the agents said and did, and the shared memory
box, all on one timeline (one step per video frame).
"""
from __future__ import annotations

from typing import Optional


def available() -> bool:
    try:
        import rerun  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def export(path: str, frames_by_cam: dict, captions: list, memory_track: Optional[list] = None,
           title: str = "Yugam run", every: int = 2) -> str:
    """frames_by_cam: {camera: [rgb, ...]}, captions: [(frame index, text)],
    memory_track: [(frame index, [lines])]. every = keep every n-th frame (smaller file)."""
    import rerun as rr
    rec = rr.RecordingStream("yugam")
    rec.save(path)
    rec.log("title", rr.TextDocument(title), static=True)
    n = max((len(f) for f in frames_by_cam.values()), default=0)
    events = sorted([(i, "log", t) for i, t in captions] + [(i, "mem", lines) for i, lines in (memory_track or [])],
                    key=lambda e: e[0])
    ei = 0
    for i in range(n):
        rec.set_time("frame", sequence=i)
        while ei < len(events) and events[ei][0] <= i:
            _, kind, data = events[ei]
            if kind == "log":
                rec.log("agents/log", rr.TextLog(str(data)))
            else:
                rec.log("memory", rr.TextDocument("\n".join(data)))
            ei += 1
        if i % every == 0 or i == n - 1:
            for cam, frames in frames_by_cam.items():
                if i < len(frames):
                    rec.log(f"cameras/{cam}", rr.Image(frames[i]))
    while ei < len(events):        # anything after the last frame
        _, kind, data = events[ei]
        rec.set_time("frame", sequence=max(n - 1, 0))
        rec.log("agents/log" if kind == "log" else "memory",
                rr.TextLog(str(data)) if kind == "log" else rr.TextDocument("\n".join(data)))
        ei += 1
    rec.flush()
    return path
