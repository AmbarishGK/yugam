"""Export reasoning runs as a dataset (LeRobot v2.1 style layout, with the reasoning as extra fields).

Each run made with --reasoning keeps runs/<run>/reasoning/steps.jsonl and a camera frame per step.
This turns them into one episode per (run, arm), one row per action:

  observation.images.front  camera frame just before the action (mp4 per episode)
  observation.state         joint angles (deg) + gripper width (m) just before the action
  action                    joint angles + gripper width the arm reached after the action
  action.tool / action.args the tool the agent called and its arguments
  reasoning.thought         why the agent did it (its own words)
  reasoning.belief          how sure it was about the object, before acting
  reasoning.expected        what it expected to happen
  reasoning.actual          what really happened
  reasoning.matched / reasoning.surprise

Use it to train or probe a reasoning VLA or a world action model, or to compare what an agent
said it would do with what really happened. The meta files follow the LeRobot v2.1 layout
(info.json, tasks.jsonl, episodes.jsonl, episodes_stats.jsonl) but it is not yet checked with the
lerobot loader. Parquet needs pyarrow (pip install -e ".[dataset]"); without it the rows are JSONL.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

TALK = {"send_message", "wait_for_message", "team_status", "get_robot_info", "recall", "what_did_i_do",
        "last_failure", "past_runs", "finish"}


def _vec(state: Optional[dict], dof: int) -> Optional[list[float]]:
    if not state:
        return None
    j = list(state.get("joints_deg") or [])[:dof]
    j += [0.0] * (dof - len(j))
    return [float(x) for x in j] + [float(state.get("gripper_width_m") or 0.0)]


def find_runs(runs_dir: str) -> list[Path]:
    return sorted(p.parent for p in Path(runs_dir).glob("*/reasoning/steps.jsonl"))


def _stats(rows: list[list[float]]) -> dict:
    cols = list(zip(*rows))
    mean = [sum(c) / len(c) for c in cols]
    std = [math.sqrt(sum((x - m) ** 2 for x in c) / len(c)) for c, m in zip(cols, mean)]
    return {"min": [min(c) for c in cols], "max": [max(c) for c in cols], "mean": mean, "std": std,
            "count": [len(rows)]}


def export(runs_dir: str, out_dir: str, fps: int = 1, robot_type: str = "yugam_sim") -> dict:
    run_dirs = find_runs(runs_dir)
    if not run_dirs:
        raise FileNotFoundError(f"no reasoning runs in {runs_dir} (run with --reasoning, or yugam learn)")
    episodes = []          # (run_dir, arm, steps, task, review)
    for rd in run_dirs:
        steps = [json.loads(x) for x in (rd / "steps.jsonl").read_text().splitlines() if x.strip()]
        review = json.loads((rd / "review.json").read_text()) if (rd / "review.json").exists() else {}
        for arm in sorted({s["arm"] for s in steps}):
            rows = [s for s in steps if s["arm"] == arm and s["tool"] not in TALK
                    and s.get("state_before") and s.get("state")]
            if rows:
                episodes.append((rd, arm, rows, review.get("task") or "robot task", review))
    if not episodes:
        raise ValueError("the reasoning runs have no action steps with robot state")
    dof = max(len(s["state"]["joints_deg"]) for _, _, rows, _, _ in episodes for s in rows)
    out = Path(out_dir)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    tasks = sorted({e[3] for e in episodes})
    task_idx = {t: i for i, t in enumerate(tasks)}
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        pa = pq = None
    names = [f"joint_{i}_deg" for i in range(dof)] + ["gripper_width_m"]
    index = 0
    ep_meta, ep_stats, reviews = [], [], []
    n_videos = 0
    h_w = None
    for e, (rd, arm, rows, task, review) in enumerate(episodes):
        cols = {k: [] for k in ("observation.state", "action", "timestamp", "frame_index", "episode_index",
                                "index", "task_index", "action.tool", "action.args", "reasoning.thought",
                                "reasoning.belief", "reasoning.expected", "reasoning.actual",
                                "reasoning.matched", "reasoning.surprise", "sim_time_s")}
        frames = []
        for k, s in enumerate(rows):
            cols["observation.state"].append(_vec(s["state_before"], dof))
            cols["action"].append(_vec(s["state"], dof))
            cols["timestamp"].append(k / fps)
            cols["frame_index"].append(k)
            cols["episode_index"].append(e)
            cols["index"].append(index)
            cols["task_index"].append(task_idx[task])
            cols["action.tool"].append(s["tool"])
            cols["action.args"].append(json.dumps(s.get("args") or {}))
            cols["reasoning.thought"].append(s.get("why") or "")
            cols["reasoning.belief"].append(s.get("belief") or "")
            cols["reasoning.expected"].append(s.get("expect") or "")
            cols["reasoning.actual"].append(s.get("actual") or "")
            cols["reasoning.matched"].append(bool(s.get("matched")))
            cols["reasoning.surprise"].append(bool(s.get("surprise")))
            cols["sim_time_s"].append(float(s.get("t") or 0.0))
            frames.append(rd / s["frame"] if s.get("frame") else None)
            index += 1
        data_dir = out / "data" / "chunk-000"
        data_dir.mkdir(parents=True, exist_ok=True)
        if pa is not None:
            pq.write_table(pa.table(cols), data_dir / f"episode_{e:06d}.parquet")
        else:
            with open(data_dir / f"episode_{e:06d}.jsonl", "w") as f:
                for k in range(len(rows)):
                    f.write(json.dumps({c: v[k] for c, v in cols.items()}) + "\n")
        if all(f is not None and f.exists() for f in frames):
            h_w = _write_video(frames, out / "videos" / "chunk-000" / "observation.images.front" /
                               f"episode_{e:06d}.mp4", fps) or h_w
            n_videos += 1
        ep_meta.append({"episode_index": e, "tasks": [task], "length": len(rows),
                        "source_run": rd.parent.name, "arm": arm, "success": review.get("success")})
        ep_stats.append({"episode_index": e, "stats": {
            "observation.state": _stats(cols["observation.state"]), "action": _stats(cols["action"]),
            "timestamp": _stats([[x] for x in cols["timestamp"]]),
            "frame_index": _stats([[x] for x in cols["frame_index"]])}})
        if review and review not in reviews:
            reviews.append(review)
    features = {
        "observation.state": {"dtype": "float32", "shape": [dof + 1], "names": names},
        "action": {"dtype": "float32", "shape": [dof + 1], "names": names},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
        "sim_time_s": {"dtype": "float32", "shape": [1], "names": None},
        "reasoning.matched": {"dtype": "bool", "shape": [1], "names": None},
        "reasoning.surprise": {"dtype": "bool", "shape": [1], "names": None},
    }
    for k in ("action.tool", "action.args", "reasoning.thought", "reasoning.belief", "reasoning.expected",
              "reasoning.actual"):
        features[k] = {"dtype": "string", "shape": [1], "names": None}
    if n_videos:
        h, w = h_w or (240, 320)
        features["observation.images.front"] = {
            "dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channels"],
            "info": {"video.fps": fps, "video.codec": "h264", "video.pix_fmt": "yuv420p", "has_audio": False}}
    info = {"codebase_version": "v2.1", "robot_type": robot_type, "total_episodes": len(episodes),
            "total_frames": index, "total_tasks": len(tasks), "total_videos": n_videos, "total_chunks": 1,
            "chunks_size": 1000, "fps": fps, "splits": {"train": f"0:{len(episodes)}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}."
                         + ("parquet" if pa is not None else "jsonl"),
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": features,
            "notes": "Exported by yugam export-dataset. One row per agent action (fps is nominal). "
                     "reasoning.* fields hold the agent's own reason, belief, expectation and the real result."}
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    _jsonl(out / "meta" / "tasks.jsonl", [{"task_index": i, "task": t} for i, t in enumerate(tasks)])
    _jsonl(out / "meta" / "episodes.jsonl", ep_meta)
    _jsonl(out / "meta" / "episodes_stats.jsonl", ep_stats)
    _jsonl(out / "meta" / "self_reviews.jsonl", reviews)
    return {"out": str(out), "episodes": len(episodes), "frames": index, "videos": n_videos,
            "format": "parquet" if pa is not None else "jsonl", "runs": len(run_dirs)}


def _jsonl(path: Path, rows: list):
    path.write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))


def _write_video(frames: list[Path], path: Path, fps: int):
    try:
        import imageio.v2 as imageio
        import numpy as np
        from PIL import Image
    except ImportError:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    imgs = [np.asarray(Image.open(f).convert("RGB")) for f in frames]
    try:
        with imageio.get_writer(str(path), fps=fps, codec="libx264", pixelformat="yuv420p",
                                macro_block_size=16) as w:
            for im in imgs:
                w.append_data(im)
    except Exception:  # noqa: BLE001  no ffmpeg: keep the jpg frames only
        return None
    return imgs[0].shape[:2]
