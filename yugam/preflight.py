"""yugam preflight: one command that checks everything before the demo.

Each check prints "ok", "WARN" or "FAIL". Every WARN and FAIL comes with a plain "Fix:" line.
At the end it prints "Ready" or a short list of what to fix.
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RENDER_TEST = r"""
import os, sys
os.environ["MUJOCO_GL"] = sys.argv[1]
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 2"/><geom type="box" size=".1 .1 .1"/></worldbody></mujoco>')
d = mujoco.MjData(m)
r = mujoco.Renderer(m, 64, 64)
mujoco.mj_forward(m, d)
r.update_scene(d)
img = r.render()
print("OK", img.shape, int(img.sum() > 0))
"""


class Report:
    def __init__(self):
        self.fixes: list[str] = []
        self.failed = False

    def ok(self, what: str):
        print(f"  ok    {what}")

    def warn(self, what: str, fix: str):
        print(f"  WARN  {what}\n        Fix: {fix}")
        self.fixes.append(fix)

    def fail(self, what: str, fix: str):
        print(f"  FAIL  {what}\n        Fix: {fix}")
        self.fixes.append(fix)
        self.failed = True

    def section(self, name: str):
        print(f"\n{name}")


def _render_works(backend: str, timeout: float = 60) -> tuple[bool, str]:
    env = dict(os.environ, MUJOCO_GL=backend)
    try:
        p = subprocess.run([sys.executable, "-c", RENDER_TEST, backend], env=env, capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "timed out"
    if p.returncode == 0 and "OK" in p.stdout:
        return True, ""
    err = (p.stderr or p.stdout).strip().splitlines()
    return False, (err[-1] if err else f"exit {p.returncode}")[:160]


def check_python(r: Report):
    r.section("1. Python and packages")
    v = sys.version_info
    if v >= (3, 10):
        r.ok(f"Python {platform.python_version()}")
    else:
        r.fail(f"Python {platform.python_version()} is too old", "use Python 3.10 or newer")
    need = [("numpy", "numpy"), ("scipy", "scipy"), ("mujoco", "mujoco"), ("openai", "openai"),
            ("PIL", "pillow"), ("imageio", "imageio"), ("dotenv", "python-dotenv")]
    missing = []
    for mod, pkg in need:
        try:
            m = __import__(mod)
            r.ok(f"{pkg} {getattr(m, '__version__', '')}".strip())
        except Exception:  # noqa: BLE001
            missing.append(pkg)
    if missing:
        r.fail("missing: " + ", ".join(missing), "run: pip install -e .")
    try:
        import imageio_ffmpeg
        r.ok(f"imageio-ffmpeg (ffmpeg at {Path(imageio_ffmpeg.get_ffmpeg_exe()).name})")
    except Exception:  # noqa: BLE001
        r.warn("imageio-ffmpeg missing, videos will be GIFs, not MP4", "run: pip install imageio-ffmpeg")


def check_render(r: Report, user_gl: str | None = None) -> str | None:
    r.section("2. Sim rendering")
    current = user_gl if user_gl is not None else os.environ.get("MUJOCO_GL", "")
    order = [current] if current else []
    sysname = platform.system()
    order += [b for b in (["glfw", "cgl"] if sysname == "Darwin" else ["egl", "osmesa", "glfw"]) if b not in order]
    working = None
    tried = []
    for b in order:
        ok, why = _render_works(b)
        tried.append((b, ok, why))
        if ok:
            working = b
            break
    for b, ok, why in tried:
        if ok:
            r.ok(f"MUJOCO_GL={b} renders")
        else:
            print(f"  --    MUJOCO_GL={b} does not work here ({why})")
    if working is None:
        if sysname == "Linux":
            r.fail("no render backend works",
                   "on Ubuntu run: sudo apt install -y libegl1 libgl1 libosmesa6 xvfb   then try again. "
                   "If EGL still fails, use a virtual screen: Xvfb :99 &  export DISPLAY=:99 MUJOCO_GL=glfw")
        elif sysname == "Darwin":
            r.fail("no render backend works", "on a Mac use MUJOCO_GL=glfw and run from a normal Terminal window")
        else:
            r.fail("no render backend works", "try MUJOCO_GL=glfw, and update your graphics driver")
        return None
    if current and working != current:
        r.warn(f"MUJOCO_GL={current} is set but does not work", f"export MUJOCO_GL={working}")
    elif not current and working != "egl":
        r.warn(f"only MUJOCO_GL={working} works here", f"export MUJOCO_GL={working}   (put it in your shell or .env)")
    os.environ["MUJOCO_GL"] = working
    return working


def check_sim_and_video(r: Report, settings):
    r.section("3. Sim run, demo video and log folder")
    t0 = time.time()
    code = ("from yugam.harness import build_team\n"
            "from yugam.harness import CELL_TASK\n"
            "h = build_team(['arm6','arm6'], seed=1, quiet=True, log=False, record=False, vision='mock', "
            "memory='off', scene='cell')\n"
            "res = h.run(CELL_TASK, llm='mock')\n"
            "h.close(save_video=False)\nprint('RESULT', res.success)\n")
    root = str(Path(__file__).resolve().parent.parent)
    env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    try:
        p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
        if "RESULT True" in p.stdout:
            r.ok(f"offline industrial cell handover works ({time.time() - t0:.0f} s)")
        else:
            tail = (p.stderr or p.stdout).strip().splitlines()[-1:] or ["no output"]
            r.fail(f"offline two arm handover did not succeed ({tail[0][:140]})",
                   "send the output of: yugam handover --seed 1")
    except subprocess.TimeoutExpired:
        r.fail("offline two arm handover took over 10 minutes", "the machine may be too slow; try a laptop with a GPU")
    try:
        import numpy as np
        from .video import write_video
        with tempfile.TemporaryDirectory() as d:
            frames = [np.full((720, 1280, 3), i * 20, dtype=np.uint8) for i in range(8)]
            out = write_video(frames, str(Path(d) / "test"))
            if out.endswith(".mp4"):
                r.ok("MP4 video writing works")
            else:
                r.warn("MP4 not possible, demo videos will be GIFs", "run: pip install imageio-ffmpeg")
    except Exception as e:  # noqa: BLE001
        r.fail(f"video writing failed: {str(e)[:120]}", "run: pip install imageio imageio-ffmpeg pillow")
    runs = Path(settings.runs_dir)
    try:
        runs.mkdir(parents=True, exist_ok=True)
        probe = runs / ".write_test"
        probe.write_text("ok")
        probe.unlink()
        r.ok(f"log folder {runs.resolve()} is writable")
    except Exception as e:  # noqa: BLE001
        r.fail(f"cannot write to {runs}: {e}", "set YUGAM_RUNS_DIR in .env to a folder you can write to")


def check_nebius(r: Report, settings, offline: bool):
    r.section("4. Nebius key and models")
    if not settings.has_key:
        r.warn("no NEBIUS_API_KEY yet (offline mode still works)",
               "copy .env.example to .env and put your key after NEBIUS_API_KEY=")
        return
    r.ok(f"key found (ends in ...{settings.api_key[-4:]}), endpoint {settings.base_url}")
    if offline:
        print("  --    skipped the live Nebius calls (--offline)")
        return
    from .llm.client import NebiusClient
    try:
        names = NebiusClient(settings).list_models()
        r.ok(f"key works, {len(names)} models available")
    except Exception as e:  # noqa: BLE001
        r.fail(f"could not list models: {str(e)[:160]}",
               "check the key in .env and the network. NEBIUS_BASE_URL should be " + settings.base_url)
        return
    for kind, env, model in (("planner", "YUGAM_PLANNER_MODEL", settings.planner_model),
                             ("vision", "YUGAM_VLM_MODEL", settings.vlm_model)):
        if model in names:
            r.ok(f"{kind} model {model} is in your list")
        else:
            close = [n for n in names if model.split("/")[-1].split("-")[0].lower() in n.lower()][:4]
            r.fail(f"{kind} model {model} is NOT in your list",
                   f"set {env}= in .env to one of: " + (", ".join(close) if close else "see: yugam models"))
    # tiny tool call
    try:
        tools = [{"type": "function", "function": {
            "name": "finish", "description": "Say the task is done.",
            "parameters": {"type": "object", "properties": {"success": {"type": "boolean"}},
                           "required": ["success"]}}}]
        c = NebiusClient(settings)
        t = c.chat([{"role": "user", "content": "Call the finish tool with success true."}], tools,
                   max_tokens=300)
        if t.tool_calls and t.tool_calls[0].name == "finish":
            r.ok(f"planner can call tools ({'native' if c.native_tools else 'text fallback'})")
        else:
            r.warn("planner answered but did not call the tool",
                   "try another planner model with YUGAM_PLANNER_MODEL, or keep --llm mock for the demo")
    except Exception as e:  # noqa: BLE001
        r.fail(f"planner call failed: {str(e)[:160]}", "check the planner model name, or try: yugam models")
    # tiny vision call on a rendered image
    try:
        from .robot.sim_mujoco import MujocoArm
        from .robot.spec import load_arm
        be = MujocoArm(load_arm("arm6"), record_camera=None)
        frame = be.read_camera("front")
        be.close()
        ans = NebiusClient(settings).ask_image(frame.rgb, "Is there a red cube in this picture? Answer yes or no.",
                                               max_tokens=50)
        if "yes" in ans.lower():
            r.ok("vision model sees the red cube in a sim picture")
        else:
            r.warn(f"vision model answered: {ans[:80]!r}",
                   "it may still work; if checks look wrong, run with --vision mock")
    except Exception as e:  # noqa: BLE001
        r.fail(f"vision call failed: {str(e)[:160]}",
               "check YUGAM_VLM_MODEL in .env, or run the demo with --vision mock")


def check_cosmos(r: Report, settings, offline: bool):
    """Only runs when Cosmos is set up in .env. Cosmos is optional, so nothing here is required."""
    if not settings.cosmos_base_url:
        return
    r.section("5. Cosmos 3 Reasoner (optional vision model)")
    r.ok(f"Cosmos endpoint {settings.cosmos_base_url}, model {settings.cosmos_model}")
    if offline:
        print("  --    skipped the live Cosmos call (--offline)")
        return
    try:
        from .perception.vlm import CosmosVLM
        from .robot.sim_mujoco import MujocoArm
        from .robot.spec import load_arm
        be = MujocoArm(load_arm("arm6"), record_camera=None)
        frame = be.read_camera("front")
        be.close()
        ans = CosmosVLM(settings).check(frame, "there is a red cube on the table")
        if ans["true"]:
            r.ok("Cosmos sees the red cube in a sim picture")
        else:
            r.warn(f"Cosmos answered no: {ans['reason'][:80]!r}",
                   "Cosmos may still work; if checks look wrong, use --vision nebius or --vision mock")
    except Exception as e:  # noqa: BLE001
        r.warn(f"Cosmos call failed: {str(e)[:160]}",
               "check COSMOS_BASE_URL, COSMOS_MODEL and the key in .env. Cosmos is optional, "
               "the demo works without it")


def run(offline: bool = False, user_gl: str | None = None) -> int:
    from .config import Settings
    print("Yugam preflight: checking everything for the demo")
    r = Report()
    check_python(r)
    if r.failed:
        print("\nNot ready. Fix the lines above first.")
        return 1
    settings = Settings.from_env()
    if check_render(r, user_gl):
        check_sim_and_video(r, settings)
    check_nebius(r, settings, offline)
    check_cosmos(r, settings, offline)
    print()
    if r.failed:
        print("Not ready. Fix these:")
    elif r.fixes:
        print("Ready for the offline demo. These would make it better:")
    else:
        print("Ready. Everything works, including Nebius.")
    for i, f in enumerate(dict.fromkeys(r.fixes), 1):
        print(f"  {i}. {f}")
    return 1 if r.failed else 0
