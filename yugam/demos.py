"""Record dense demonstrations for ACT (and DAgger style correction data) in a LeRobot v2.1 layout.

Why a second exporter: yugam export-dataset writes one row per agent ACTION (a few dozen rows per
run, with the reasoning text). That is right for reasoning models, but far too sparse for ACT,
which learns from a steady stream of (camera, joint state) -> next joint targets at a fixed rate.
This module records that stream while the agent (or the scripted planner) does the task in sim:

  observation.state           joint angles (deg) + gripper width (m), every arm in the station
  observation.images.<cam>    camera at the same rate (mp4 per episode)
  action                      the next joint angles + gripper width (position control, like the arms)
  label.tool                  the skill running at that moment (pick, place, verify, go_home, ...)
  label.recovery              True from a failure until the next verified success: the agent is
                              correcting itself. These are the DAgger style correction frames.
  label.slip                  True on the frame where the part slipped out of the gripper (--chaos)
  next.done                   True on the last frame
  episode success             in meta/episodes.jsonl (checked by camera)

How it maps to Track 2 approach "ACT / DAgger":
  1. yugam record-demos --scene sort --episodes 50 --chaos 0.3   (sim demos, some with slips)
  2. train ACT with LeRobot on the folder (command in the README; flags depend on the lerobot
     version, so check `lerobot-train --help` on the GPU box first)
  3. run the policy, and when it fails let the agent take over (recovery frames are labelled);
     add those episodes and train again. That loop is DAgger in spirit: the expert (agent +
     planner) labels the states the policy actually visits.
On real arms, record the same columns from the BluPe telemetry or teleop; the column names stay.

Not yet checked with the lerobot loader itself (no GPU or lerobot install here).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


class _Tap(list):
    """Stands in for world.frames: calls back on every recorded frame and keeps only the newest."""

    def __init__(self, cb):
        super().__init__()
        self.cb = cb

    def append(self, img):
        self.cb(img)
        if len(self) >= 2:
            del self[0]
        super().append(img)


class _Recorder:
    def __init__(self, world, robots: dict, tools: dict, video_path: Path, fps: int):
        self.world, self.robots, self.fps = world, robots, fps
        self.rows: list[dict] = []
        self.cur_tool = {n: "" for n in robots}
        self.recovering = {n: False for n in robots}
        self._drops = world.chaos_drops_left
        self.writer = None
        self.shape = None
        try:
            import imageio.v2 as imageio
            video_path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = imageio.get_writer(str(video_path), fps=fps, codec="libx264",
                                             pixelformat="yuv420p", macro_block_size=16)
        except Exception:  # noqa: BLE001  no ffmpeg: rows only
            self.writer = None
        for n, reg in tools.items():
            self._wrap(n, reg)
        world.frames = _Tap(self.on_frame)
        world.frames_by_cam = {c: _NullList() for c in world.record_cameras}

    def _wrap(self, arm: str, reg) -> None:
        orig = reg.call

        def call(name, args, _orig=orig):
            self.cur_tool[arm] = name
            res = _orig(name, args)
            if isinstance(res, dict):
                if name == "verify" and res.get("success"):
                    self.recovering[arm] = False
                elif res.get("ok") is False or (name == "verify" and res.get("success") is False):
                    self.recovering[arm] = True
            return res
        reg.call = call

    def on_frame(self, img) -> None:
        state = []
        for n, rb in self.robots.items():
            s = rb.state()
            state += [float(x) for x in s["joints_deg"]] + [float(s["gripper_width_m"])]
        slip = self.world.chaos_drops_left < self._drops
        self._drops = self.world.chaos_drops_left
        self.rows.append({"state": state, "tool": ",".join(self.cur_tool[n] for n in self.robots),
                          "recovery": any(self.recovering.values()), "slip": bool(slip)})
        if self.writer is not None:
            self.shape = img.shape[:2]
            self.writer.append_data(np.asarray(img, np.uint8))

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()


class _NullList(list):
    def append(self, _):   # other cameras are not kept while recording demos
        pass


def record(out_dir: str, episodes: int = 10, arms: str = "arm6,arm6", scene: str = "sort", fps: int = 10,
           chaos: float = 0.0, seed0: int = 0, limits: str = "blupe", llm: str = "mock",
           record_size=(320, 240)) -> dict:
    from .harness import build, build_team, make_llm
    out = Path(out_dir)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    data_dir = out / "data" / "chunk-000"
    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        pa = pq = None
    names_arms = [a for a in arms.split(",") if a]
    team = len(names_arms) == 2
    ep_meta, tasks, index, h_w, n_videos, state_names = [], {}, 0, None, 0, None
    ok_count = 0
    for e in range(episodes):
        seed = seed0 + e
        if team:
            h = build_team(names_arms, seed=seed, scene=scene, limits=limits, record=True, log=False,
                           quiet=True, memory="off", chaos_drop=chaos)
            robots, tools, world = dict(h.robots), dict(h.tools), h.world
        else:
            h = build(names_arms[0], seed=seed, scene=scene, limits=limits, record=True, log=False,
                      quiet=True, memory="off", chaos_drop=chaos)
            robots, tools = {h.robot.spec.name: h.robot}, {h.robot.spec.name: h.tools}
            world = h.robot.backend.world
        world.record_every = 1.0 / fps
        world.record_size = record_size
        vid = out / "videos" / "chunk-000" / "observation.images.front" / f"episode_{e:06d}.mp4"
        rec = _Recorder(world, robots, tools, vid, fps)
        task = h.default_task
        try:
            if team:
                r = h.run(task, llm=llm, max_steps=60)
                success = r.success
            else:
                r = h.run(task, make_llm(llm, h.settings), 60)
                success = r.verified_success
        finally:
            rec.close()
            h.close(save_video=False)
        rows = rec.rows
        if len(rows) < 2:
            continue
        if state_names is None:
            state_names = []
            for n, rb in robots.items():
                state_names += [f"{n}_joint_{i}_deg" for i in range(rb.dof)] + [f"{n}_gripper_width_m"]
        ti = tasks.setdefault(task, len(tasks))
        cols = {k: [] for k in ("observation.state", "action", "timestamp", "frame_index", "episode_index",
                                "index", "task_index", "next.done", "label.tool", "label.recovery",
                                "label.slip")}
        for k, row in enumerate(rows):
            nxt = rows[min(k + 1, len(rows) - 1)]["state"]
            cols["observation.state"].append(row["state"])
            cols["action"].append(nxt)
            cols["timestamp"].append(k / fps)
            cols["frame_index"].append(k)
            cols["episode_index"].append(e)
            cols["index"].append(index)
            cols["task_index"].append(ti)
            cols["next.done"].append(k == len(rows) - 1)
            cols["label.tool"].append(row["tool"])
            cols["label.recovery"].append(row["recovery"])
            cols["label.slip"].append(row["slip"])
            index += 1
        if pa is not None:
            pq.write_table(pa.table(cols), data_dir / f"episode_{e:06d}.parquet")
        else:
            with open(data_dir / f"episode_{e:06d}.jsonl", "w") as f:
                for k in range(len(rows)):
                    f.write(json.dumps({c: v[k] for c, v in cols.items()}) + "\n")
        if rec.writer is not None and vid.exists():
            n_videos += 1
            h_w = rec.shape or h_w
        ok_count += bool(success)
        ep_meta.append({"episode_index": e, "tasks": [task], "length": len(rows), "seed": seed,
                        "success": success, "slips": int(sum(cols["label.slip"])),
                        "recovery_frames": int(sum(cols["label.recovery"]))})
    dim = len(state_names or [])
    features = {
        "observation.state": {"dtype": "float32", "shape": [dim], "names": state_names},
        "action": {"dtype": "float32", "shape": [dim], "names": state_names},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
        "next.done": {"dtype": "bool", "shape": [1], "names": None},
        "label.recovery": {"dtype": "bool", "shape": [1], "names": None},
        "label.slip": {"dtype": "bool", "shape": [1], "names": None},
        "label.tool": {"dtype": "string", "shape": [1], "names": None},
    }
    if n_videos:
        h, w = h_w or (record_size[1], record_size[0])
        features["observation.images.front"] = {
            "dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channels"],
            "info": {"video.fps": fps, "video.codec": "h264", "video.pix_fmt": "yuv420p", "has_audio": False}}
    info = {"codebase_version": "v2.1", "robot_type": f"yugam_sim_{'_'.join(names_arms)}",
            "total_episodes": len(ep_meta), "total_frames": index, "total_tasks": len(tasks),
            "total_videos": n_videos, "total_chunks": 1, "chunks_size": 1000, "fps": fps,
            "splits": {"train": f"0:{len(ep_meta)}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}."
                         + ("parquet" if pa is not None else "jsonl"),
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": features,
            "notes": "Recorded by yugam record-demos: dense sim demos for ACT. action = next joint state. "
                     "label.recovery marks DAgger style correction frames, label.slip the slip moment."}
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    _jsonl(out / "meta" / "tasks.jsonl", [{"task_index": i, "task": t} for t, i in tasks.items()])
    _jsonl(out / "meta" / "episodes.jsonl", ep_meta)
    _jsonl(out / "meta" / "episodes_stats.jsonl", [])
    return {"out": str(out), "episodes": len(ep_meta), "frames": index, "videos": n_videos,
            "successes": ok_count, "fps": fps,
            "slip_episodes": sum(1 for m in ep_meta if m["slips"]),
            "recovery_frames": sum(m["recovery_frames"] for m in ep_meta)}


def _jsonl(path: Path, rows: list) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def lerobot_train_hint(dataset_dir: str, steps: int = 20000) -> str:
    """The training command we expect for recent lerobot versions. Flags change between versions,
    so check `lerobot-train --help` (or `python -m lerobot.scripts.train --help`) first."""
    return (f"lerobot-train --policy.type=act --dataset.repo_id=local/yugam_demos "
            f"--dataset.root={dataset_dir} --steps={steps} --batch_size=8 "
            f"--output_dir=outputs/act_yugam --policy.device=cuda")

