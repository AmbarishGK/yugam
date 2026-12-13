"""Command line tool.

  yugam preflight                  checks EVERYTHING for demo day and says plainly what to fix
  yugam check                      quick check: install, sim render, Nebius key
  yugam models                     list models your Nebius key can use
  yugam video                      one command: the polished side by side demo video (demo.mp4)
  yugam video --chaos 0.5          same, but the gripper drops the cube so you see the recovery
  yugam memory                     what the arms remember from earlier runs (--clear to forget)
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
                   memory="off" if a.no_memory else "auto", scene=a.scene)
    task = a.task or (CELL_TASK if a.scene == "cell" else HANDOVER_TASK)
    try:
        res = h.run(task, llm=a.llm, model=a.model, max_steps=a.max_steps)
    finally:
        video = h.close(save_video=not a.no_video, rerun=getattr(a, "rerun", False))
    print(f"\nResult: {'SUCCESS' if res.success else 'FAILED' if res.success is False else 'NOT CHECKED'}"
          f"   log: {h.log.dir}" + (f"   video: {video}" if video else ""))
    if h.rerun_path:
        print(f"Rerun recording: {h.rerun_path}   open it with: rerun {h.rerun_path}")
    return 0 if res.success else 1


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
              memory="off" if a.no_memory else "auto")
    try:
        res = h.run(a.task, make_llm(a.llm, h.settings, a.model), a.max_steps)
    finally:
        video = h.close(save_video=not a.no_video)
    print(f"\nResult: verified={res.verified_success}   log: {res.run_dir}" + (f"   video: {video}" if video else ""))
    return 0 if res.verified_success else 1


def cmd_bench(a) -> int:
    from .harness import build, build_team, make_llm
    rows = []
    for arms in a.teams.split(";"):
        for seed in range(a.seeds):
            h = build_team(arms.split(","), seed=seed, quiet=True, log=False, record=False, chaos_drop=a.chaos,
                           scene=a.scene)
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
    b.set_defaults(fn=cmd_bench)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
