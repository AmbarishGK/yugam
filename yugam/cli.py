"""Command line tool.

  yugam preflight                  checks EVERYTHING for demo day and says plainly what to fix
  yugam check                      quick check: install, sim render, Nebius key
  yugam models                     list models your Nebius key can use
  yugam video                      one command: the polished side by side demo video (demo.mp4)
  yugam video --chaos 0.5          same, but the gripper drops the cube so you see the recovery
  yugam memory                     what the arms remember from earlier runs (--clear to forget)
  yugam learn                      reasoning memory demo: run 1 slips and learns a lesson, run 2 uses it
  yugam handover --reasoning       any run with step records, beliefs, lessons and self-review
  yugam export-dataset --out ds    reasoning runs as a LeRobot style dataset with reasoning fields
  yugam handover                   main demo: industrial cell, arm A hands a part to arm B for the fixture
  yugam handover --scene cubes     the plain cube version (fallback)
  yugam handover --llm nebius      same, but each arm is planned by a Nebius model
  yugam demo "put the red cube on the blue tray"     one arm, one task
  yugam bench                      success rate over many seeds and arm types
"""
from __future__ import annotations

import argparse
import json
import os
import sys

_USER_GL = os.environ.get("MUJOCO_GL", "")
os.environ.setdefault("MUJOCO_GL", "egl")

HANDOVER_TASK = "Hand the red cube from A to B, and B puts it on the blue tray."
CELL_TASK = ("Move the red part from station 1 to station 2: A picks it from the infeed conveyor and hands it "
             "to B, and B loads it into the fixture.")


def cmd_check(a) -> int:
    from .config import Settings
    ok = True
    print("Python", sys.version.split()[0])
    for mod in ("numpy", "mujoco", "openai", "PIL", "scipy", "imageio"):
        try:
            m = __import__(mod)
            print(f"  ok   {mod} {getattr(m, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  FAIL {mod}: {e}")
    try:
        from .robot.sim_mujoco import MujocoArm
        from .robot.spec import load_arm
        be = MujocoArm(load_arm("arm6"), record_camera=None)
        img = be.read_camera("overhead").rgb
        be.close()
        print(f"  ok   sim renders ({img.shape[1]}x{img.shape[0]}, MUJOCO_GL={os.environ.get('MUJOCO_GL')})")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"  FAIL sim render: {e}\n       Try MUJOCO_GL=egl or MUJOCO_GL=osmesa, or on a Mac MUJOCO_GL=glfw")
    s = Settings.from_env()
    if not s.has_key:
        print("  --   no NEBIUS_API_KEY set (fine for mock mode). Copy .env.example to .env and add your key.")
    else:
        try:
            from .llm.client import NebiusClient
            names = NebiusClient(s).list_models()
            print(f"  ok   Nebius key works, {len(names)} models")
            for m in (s.planner_model, s.vlm_model):
                print(f"  {'ok  ' if m in names else 'WARN'} model {m} {'found' if m in names else 'NOT in your list'}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  FAIL Nebius call: {e}")
    print("All good." if ok else "Some checks failed.")
    return 0 if ok else 1


def cmd_models(a) -> int:
    from .config import Settings
    from .llm.client import NebiusClient
    for m in NebiusClient(Settings.from_env()).list_models():
        print(m)
    return 0


def _vision(a) -> str:
    """Default vision: offline stand in with mock planners, the real Nebius model with --llm nebius."""
    if getattr(a, "vision", None):
        return a.vision
    return "nebius" if a.llm == "nebius" else "mock"


def cmd_mcp(a) -> int:
    from .mcp_server import main
    return main(arm=a.arm, seed=a.seed, chaos=a.chaos, vision=a.vision, record=a.record)


def cmd_preflight(a) -> int:
    from .preflight import run
    return run(offline=a.offline, user_gl=_USER_GL)


def cmd_handover(a) -> int:
    from .harness import build_team
    polished = getattr(a, "polished", False)
    h = build_team(a.arms.split(","), seed=a.seed, gap=a.gap, chaos_drop=a.chaos, record=not a.no_video,
                   task_name="handover", vision=_vision(a), polished=polished,
                   memory="off" if a.no_memory else "auto", scene=a.scene,
                   reasoning=getattr(a, "reasoning", False))
    task = a.task or (CELL_TASK if a.scene == "cell" else HANDOVER_TASK)
    try:
        res = h.run(task, llm=a.llm, model=a.model, max_steps=a.max_steps)
    finally:
        video = h.close(save_video=not a.no_video, rerun=getattr(a, "rerun", False))
    print(f"\nResult: {'SUCCESS' if res.success else 'FAILED' if res.success is False else 'NOT CHECKED'}"
          f"   log: {h.log.dir}" + (f"   video: {video}" if video else ""))
    if h.last_review:
        _print_review(h.last_review, h.memory.display)
    if h.rerun_path:
        print(f"Rerun recording: {h.rerun_path}   open it with: rerun {h.rerun_path}")
    return 0 if res.success else 1


def cmd_sort(a) -> int:
    """Track 2 known scene practice: sort parts into bins, then park. One arm, or two side by side."""
    from .harness import build, build_team, make_llm
    two = "," in a.arms
    if two:
        h = build_team(a.arms.split(","), seed=a.seed, gap=a.gap, chaos_drop=a.chaos, record=not a.no_video,
                       task_name="sort", vision=_vision(a), polished=a.polished,
                       memory="off" if a.no_memory else "auto", scene="sort", reasoning=a.reasoning,
                       limits=a.limits)
    else:
        h = build(a.arms, seed=a.seed, chaos_drop=a.chaos, vision=_vision(a), record=not a.no_video,
                  task_name="sort", memory="off" if a.no_memory else "auto", reasoning=a.reasoning,
                  scene="sort", limits=a.limits)
    task = a.task or h.default_task
    print(f"Task: {task}   limits: {a.limits}")
    try:
        if two:
            res = h.run(task, llm=a.llm, model=a.model, max_steps=a.max_steps)
            ok = res.success
        else:
            res = h.run(task, make_llm(a.llm, h.settings, a.model), a.max_steps)
            ok = res.verified_success
    finally:
        video = h.close(save_video=not a.no_video)
    robots = h.robots if two else {h.robot.spec.name: h.robot}
    caps = []
    for n, rb in robots.items():
        caps.append(f"{n}: parked at {rb.state()['tool_pos_m']}" +
                    (f", fastest joint move this run {rb.max_step_deg_seen:.1f} deg per 100 ms (cap "
                     f"{rb.guard.cfg.max_step_deg:.0f})" if rb.guard.cfg.max_step_deg else ""))
    print("\n".join(caps))
    print(f"\nResult: {'SUCCESS' if ok else 'FAILED' if ok is False else 'NOT CHECKED'}   log: {h.log.dir}"
          + (f"   video: {video}" if video else ""))
    if h.last_review:
        _print_review(h.last_review)
    return 0 if ok else 1


def cmd_blupe_check(a) -> int:
    """Dry run of the BluPe backend: moves, gripper and park through the real safety path, no network."""
    from .robot.blupe import dry_run_check
    rep = dry_run_check(a.arm, a.log)
    for m in rep["moves"]:
        print(f"move to {m['target']}: {'ok' if m['ok'] else 'REFUSED'} ({m['message']})")
    print(f"park: {'ok' if rep['park_ok'] else 'FAILED'}")
    print(f"commands sent: {rep['commands_sent']}   fastest joint: {rep['worst_deg_per_100ms']} deg per 100 ms "
          f"(cap {rep['cap_deg']:.0f})   cap breaches: {rep['cap_breaches']}")
    if rep["log"]:
        print(f"command log: {rep['log']}")
    print("This is a dry run. The live BluPe transport needs their API docs (see yugam/robot/blupe.py).")
    ok = rep["park_ok"] and rep["cap_breaches"] == 0 and all(m["ok"] for m in rep["moves"])
    return 0 if ok else 1


def cmd_serve(a) -> int:
    from .server import serve
    serve(a.arms, a.host, a.port, a.seed, a.limits, a.llm, a.backend, a.vision)
    return 0


def cmd_record_demos(a) -> int:
    from .demos import lerobot_train_hint, record
    rep = record(a.out, episodes=a.episodes, arms=a.arms, scene="sort", fps=a.fps, chaos=a.chaos,
                 seed0=a.seed, limits=a.limits, llm=a.llm)
    print(f"Recorded {rep['episodes']} episodes, {rep['frames']} frames at {rep['fps']} fps, "
          f"{rep['videos']} videos, {rep['successes']} checked successes.")
    print(f"Episodes with a slip: {rep['slip_episodes']}   recovery (correction) frames: {rep['recovery_frames']}")
    print(f"Dataset: {rep['out']}")
    print("Train ACT on a GPU box (flags depend on the lerobot version, check --help first):")
    print("  " + lerobot_train_hint(rep["out"]))
    return 0 if rep["episodes"] else 1


def cmd_memory(a) -> int:
    from pathlib import Path

    from .config import Settings
    from .memory import Memory
    s = Settings.from_env()
    path = Path(os.getenv("YUGAM_MEMORY_FILE") or Path(s.runs_dir) / "memory.json")
    if a.clear:
        if path.exists():
            path.unlink()
        print(f"Forgot all earlier runs ({path} removed).")
        return 0
    m = Memory(str(path))
    try:
        extra = json.loads(path.read_text()) if path.exists() else {}
    except Exception:  # noqa: BLE001
        extra = {}
    if extra.get("lessons"):
        print(f"Lessons from self-review in {path} (confidence 0..1):")
        for x in sorted(extra["lessons"], key=lambda x: -x.get("confidence", 0)):
            print(f"  {x.get('confidence', 0):.2f}  {x['text']}  (helped {x.get('worked', 0)}, "
                  f"did not help {x.get('failed', 0)})")
        for r in extra.get("reviews", [])[-2:]:
            print(f"  last review: {r.get('summary')}")
        print()
    if not m.past:
        print(f"No earlier runs remembered yet ({path}).")
        return 0
    print(f"Earlier runs remembered in {path}:")
    for r in m.past[-a.last:]:
        res = {True: "success", False: "failed", None: "not checked"}[r.get("success")]
        print(f"\n  {r.get('when')}  {r.get('scene', '')}  -> {res}  ({r.get('steps')} steps, "
              f"{r.get('failures')} failed steps)")
        for lesson in r.get("lessons", []):
            print(f"     lesson: {lesson}")
        objs = ", ".join(f"{n} at {p}" for n, p in (r.get("final_objects") or {}).items() if "tray" not in n)
        if objs:
            print(f"     ended with: {objs}")
    return 0


def _print_review(rev: dict, show=lambda x: x) -> None:
    print("Self-review: " + show(rev["summary"]))
    for x in rev.get("surprises", [])[:3]:
        print("   surprise: " + show(x))
    for x in rev.get("new_lessons", []):
        print("   new lesson: " + show(x))
    for x in rev.get("confirmed", []):
        print("   lesson helped: " + show(x))
    for x in rev.get("weakened", []):
        print("   lesson did not help: " + show(x))


def cmd_learn(a) -> int:
    """Run 1 has a slippery grasp and writes a lesson in its self-review. Run 2 reads it and uses it."""
    from pathlib import Path

    from .config import Settings
    from .harness import build_team
    s = Settings.from_env()
    path = Path(a.memory_file or Path(s.runs_dir) / "learn_memory.json")
    if path.exists() and not a.keep:
        path.unlink()
    task = a.task or (CELL_TASK if a.scene == "cell" else HANDOVER_TASK)
    rows = []
    for run in range(1, a.runs + 1):
        print(f"\n=== Run {run} of {a.runs} (chaos {a.chaos}: the first grasp in a run slips unless it is firm) ===")
        h = build_team(a.arms.split(","), seed=a.seed, chaos_drop=a.chaos, record=a.video, polished=a.video,
                       task_name=f"learn-run{run}", quiet=not a.verbose, memory=str(path), scene=a.scene,
                       vision=_vision(a), reasoning=True)
        try:
            res = h.run(task, llm=a.llm, model=a.model, max_steps=a.max_steps)
        finally:
            video = h.close(save_video=a.video)
        rev, rm, show = h.last_review or {}, h.memory.reasoning, h.memory.display
        used = [x for x in rm.lessons if x["id"] in rm.used_lessons]
        print(f"Result: {'SUCCESS' if res.success else 'FAILED'}   log: {h.log.dir}"
              + (f"   video: {video}" if video else ""))
        _print_review(rev, show)
        rows.append((run, res.success, len(rev.get("surprises", [])), rev.get("summary", ""),
                     show(used[0]["short"]) if used else "-"))
    print("\nWhat changed between runs")
    print(f"  {'run':4s} {'result':8s} {'surprises':10s} lesson used before acting")
    for run, ok, n, _, les in rows:
        print(f"  {run:<4d} {'SUCCESS' if ok else 'FAILED':8s} {n:<10d} {les}")
    final = sorted(rm.lessons, key=lambda x: -x["confidence"])[:3]
    if final:
        print("\nLessons now (confidence goes up when a lesson helps, down when it does not):")
        for x in final:
            print(f"  {x['confidence']:.2f}  {show(x['text'])}  (helped {x.get('worked', 0)}, "
                  f"did not help {x.get('failed', 0)})")
    print(f"\nMemory file: {path}   step records: {s.runs_dir}/*learn-run*/reasoning/steps.jsonl")
    print("Next: yugam export-dataset --out runs/dataset")
    return 0 if rows and rows[-1][1] else 1


def cmd_export_dataset(a) -> int:
    from .config import Settings
    from .dataset import export
    s = Settings.from_env()
    info = export(a.runs_dir or s.runs_dir, a.out, fps=a.fps)
    print(f"Wrote {info['episodes']} episodes, {info['frames']} steps, {info['videos']} videos from "
          f"{info['runs']} runs to {info['out']} ({info['format']}).")
    print("Layout follows LeRobot v2.1 (meta/info.json, data/, videos/), with reasoning.* columns. "
          "Not yet checked with the lerobot loader.")
    return 0


def cmd_video(a) -> int:
    a.polished = True
    a.no_video = False
    rc = cmd_handover(a)
    print("Open the video above to show the judges. Run again with --seed N for another table layout.")
    return rc


def cmd_demo(a) -> int:
    from .harness import build, make_llm
    vision = "nebius" if a.vlm else _vision(a)
    h = build(a.arm, seed=a.seed, chaos_drop=a.chaos, vision=vision, record=not a.no_video, task_name=a.task,
              memory="off" if a.no_memory else "auto", reasoning=a.reasoning)
    try:
        res = h.run(a.task, make_llm(a.llm, h.settings, a.model), a.max_steps)
    finally:
        video = h.close(save_video=not a.no_video)
    print(f"\nResult: verified={res.verified_success}   log: {res.run_dir}" + (f"   video: {video}" if video else ""))
    if h.last_review:
        _print_review(h.last_review)
    return 0 if res.verified_success else 1


def cmd_bench(a) -> int:
    from .harness import build, build_team, make_llm
    rows = []
    for arms in a.teams.split(";"):
        for seed in range(a.seeds):
            h = build_team(arms.split(","), seed=seed, quiet=True, log=False, record=False, chaos_drop=a.chaos,
                           scene=a.scene, reasoning=a.reasoning)
            r = h.run(CELL_TASK if a.scene == "cell" else HANDOVER_TASK, llm=a.llm, model=a.model)
            h.close(save_video=False)
            rows.append(("handover " + arms, seed, bool(r.success)))
            print(f"handover {arms:12s} seed {seed}: {'ok' if r.success else 'FAIL'}", flush=True)
    for arm in a.single.split(","):
        if not arm:
            continue
        for seed in range(a.seeds):
            h = build(arm, seed=seed, quiet=True, log=False, record=False, chaos_drop=a.chaos)
            r = h.run("put the red cube on the blue tray", make_llm(a.llm, h.settings, a.model))
            h.close(save_video=False)
            rows.append(("pick-place " + arm, seed, bool(r.verified_success)))
            print(f"pick-place {arm:10s} seed {seed}: {'ok' if r.verified_success else 'FAIL'}", flush=True)
    by = {}
    for name, _, ok in rows:
        by.setdefault(name, []).append(ok)
    print("\nSuccess rate")
    for name, oks in by.items():
        print(f"  {name:28s} {sum(oks)}/{len(oks)}")
    if a.json:
        print(json.dumps({k: sum(v) / len(v) for k, v in by.items()}))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="yugam", description="Agentic harness for robot arms")
    sub = p.add_subparsers(dest="cmd", required=True)
    pf = sub.add_parser("preflight", help="check everything for demo day and say what to fix")
    pf.add_argument("--offline", action="store_true", help="skip the live Nebius calls")
    pf.set_defaults(fn=cmd_preflight)
    mc = sub.add_parser("mcp", help="run Yugam as an MCP server (stdio) so Claude or another MCP client "
                                    "can drive a sim arm through the safety guard")
    mc.add_argument("--arm", default="arm6")
    mc.add_argument("--seed", type=int, default=0)
    mc.add_argument("--chaos", type=float, default=0.0)
    mc.add_argument("--vision", default="mock", choices=["mock", "nebius", "cosmos", "off"])
    mc.add_argument("--record", action="store_true", help="save a video when the client disconnects")
    mc.set_defaults(fn=cmd_mcp)
    sub.add_parser("check", help="quick check of install, sim and Nebius key").set_defaults(fn=cmd_check)
    sub.add_parser("models", help="list Nebius models").set_defaults(fn=cmd_models)
    mm = sub.add_parser("memory", help="show what the arms remember from earlier runs")
    mm.add_argument("--clear", action="store_true", help="forget all earlier runs")
    mm.add_argument("--last", type=int, default=5)
    mm.set_defaults(fn=cmd_memory)

    def common(sp):
        sp.add_argument("--llm", default="mock", choices=["mock", "nebius"], help="planner (default mock)")
        sp.add_argument("--model", default=None, help="Nebius model id (default from .env)")
        sp.add_argument("--seed", type=int, default=1)
        sp.add_argument("--chaos", type=float, default=0.0, help="chance the gripper drops the object (0..1)")
        sp.add_argument("--max-steps", type=int, default=30)
        sp.add_argument("--no-video", action="store_true")
        sp.add_argument("--no-memory", action="store_true", help="do not read or save runs/memory.json")
        sp.add_argument("--reasoning", action="store_true",
                        help="reasoning memory: step records, beliefs, lessons and a self-review after the run")
        sp.add_argument("--vision", default=None, choices=["mock", "nebius", "cosmos", "off"],
                        help="vision model for second looks and recovery; cosmos = NVIDIA Cosmos 3 "
                             "Reasoner (needs COSMOS_BASE_URL or NVIDIA_API_KEY) "
                             "(default: mock with --llm mock, nebius with --llm nebius)")

    h = sub.add_parser("handover", help="two arms hand a cube over (main demo)")
    common(h)
    h.add_argument("--arms", default="arm6,arm6", help="giver,receiver presets, for example arm4,arm7")
    h.add_argument("--gap", type=float, default=0.75, help="distance between the two arm bases (m)")
    h.add_argument("--task", default=None, help="default: move the red part into the fixture (cell) "
                                                 "or the red cube onto the blue tray (cubes)")
    h.add_argument("--scene", default="cell", choices=["cell", "cubes"],
                   help="cell: industrial cell with conveyor and fixture (default). cubes: plain table, the fallback")
    h.add_argument("--polished", action="store_true", help="two camera side by side demo video (demo.mp4)")
    h.add_argument("--rerun", action="store_true",
                   help="also save run.rrd for the Rerun viewer (pip install -e \".[viewer]\")")
    h.set_defaults(fn=cmd_handover)

    so = sub.add_parser("sort", help="Track 2 known scene: sort parts into bins and park, with the BluPe "
                                     "speed cap (20 deg per 100 ms)")
    common(so)
    so.add_argument("--arms", default="arm6,arm6",
                    help="one preset (for example so101) for one arm, or two (arm6,arm6) for two arms side by side")
    so.add_argument("--gap", type=float, default=0.6, help="distance between the two arm bases (m)")
    so.add_argument("--task", default=None, help="default: the scene's own sort task")
    so.add_argument("--limits", default="blupe", choices=["blupe", "default"],
                    help="blupe: max 20 deg per joint in any 100 ms, workspace from BLUPE_WORKSPACE (default)")
    so.add_argument("--polished", action="store_true", help="two camera demo video (two arms only)")
    so.set_defaults(fn=cmd_sort, max_steps=60)

    bc = sub.add_parser("blupe-check", help="dry run of the BluPe station backend: speed cap, workspace, park")
    bc.add_argument("--arm", default="so101", help="so101, arm6 (YAM-like) or a .urdf path")
    bc.add_argument("--log", default=None, help="write every command to this JSON lines file")
    bc.set_defaults(fn=cmd_blupe_check)

    sv = sub.add_parser("serve", help="web dashboard and HTTP API: send commands, see camera, arm positions "
                                      "and the action log")
    sv.add_argument("--arms", default="arm6,arm6", help="two presets for two arms side by side, or one (so101)")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--seed", type=int, default=0)
    sv.add_argument("--limits", default="blupe", choices=["blupe", "default"])
    sv.add_argument("--llm", default="mock", choices=["mock", "nebius"], help="planner for /api/task")
    sv.add_argument("--backend", default="sim", choices=["sim", "blupe"],
                    help="sim, or blupe (one arm; dry run until the BluPe transport is filled in)")
    sv.add_argument("--vision", default="mock", choices=["mock", "nebius", "cosmos", "off"])
    sv.set_defaults(fn=cmd_serve)

    rd = sub.add_parser("record-demos", help="dense sim demos for ACT / DAgger (LeRobot v2.1 layout) with "
                                             "slip and recovery labels")
    rd.add_argument("--out", default="runs/demos", help="output folder")
    rd.add_argument("--episodes", type=int, default=10)
    rd.add_argument("--arms", default="arm6,arm6", help="two presets (dual station) or one (so101)")
    rd.add_argument("--fps", type=int, default=10)
    rd.add_argument("--chaos", type=float, default=0.3, help="chance a held part slips (gives correction data)")
    rd.add_argument("--seed", type=int, default=0, help="first seed; episode i uses seed + i")
    rd.add_argument("--limits", default="blupe", choices=["blupe", "default"])
    rd.add_argument("--llm", default="mock", choices=["mock", "nebius"])
    rd.set_defaults(fn=cmd_record_demos)

    v = sub.add_parser("video", help="one command: polished side by side demo video")
    common(v)
    v.add_argument("--arms", default="arm6,arm6")
    v.add_argument("--gap", type=float, default=0.75)
    v.add_argument("--task", default=None)
    v.add_argument("--scene", default="cell", choices=["cell", "cubes"])
    v.add_argument("--rerun", action="store_true",
                   help="also save run.rrd for the Rerun viewer (pip install -e \".[viewer]\")")
    v.set_defaults(fn=cmd_video)

    d = sub.add_parser("demo", help="one arm does one task")
    common(d)
    d.add_argument("task", nargs="?", default="put the red cube on the blue tray")
    d.add_argument("--arm", default="arm6", help="arm3..arm7, so101, or a .urdf path")
    d.add_argument("--vlm", action="store_true", help="same as --vision nebius")
    d.set_defaults(fn=cmd_demo)

    b = sub.add_parser("bench", help="success rate over seeds")
    b.add_argument("--llm", default="mock", choices=["mock", "nebius"])
    b.add_argument("--model", default=None)
    b.add_argument("--seeds", type=int, default=3)
    b.add_argument("--teams", default="arm6,arm6;arm4,arm7")
    b.add_argument("--single", default="arm4,arm6")
    b.add_argument("--chaos", type=float, default=0.0)
    b.add_argument("--scene", default="cell", choices=["cell", "cubes"])
    b.add_argument("--json", action="store_true")
    b.add_argument("--reasoning", action="store_true", help="turn on the reasoning memory for the team runs")
    b.set_defaults(fn=cmd_bench)

    ln = sub.add_parser("learn", help="reasoning memory demo: run 1 slips and writes a lesson, run 2 uses it")
    common(ln)
    ln.set_defaults(chaos=1.0)
    ln.add_argument("--runs", type=int, default=2)
    ln.add_argument("--arms", default="arm6,arm6")
    ln.add_argument("--scene", default="cell", choices=["cell", "cubes"])
    ln.add_argument("--task", default=None)
    ln.add_argument("--video", action="store_true", help="save a polished video of each run")
    ln.add_argument("--verbose", action="store_true", help="print every step")
    ln.add_argument("--keep", action="store_true", help="keep lessons from earlier learn sessions")
    ln.add_argument("--memory-file", default=None, help="default runs/learn_memory.json")
    ln.set_defaults(fn=cmd_learn)

    ex = sub.add_parser("export-dataset", help="reasoning runs as a LeRobot style dataset with reasoning fields")
    ex.add_argument("--out", default="runs/dataset")
    ex.add_argument("--runs-dir", default=None, help="default runs/")
    ex.add_argument("--fps", type=int, default=1)
    ex.set_defaults(fn=cmd_export_dataset)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
