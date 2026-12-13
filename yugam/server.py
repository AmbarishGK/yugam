"""Web dashboard and HTTP API: dispatch commands to the arms and stream telemetry.

Run:  yugam serve                       (two YAM-like arms, sort scene, sim)
      yugam serve --arms so101          (one SO-101)
      open http://127.0.0.1:8765

Routes (JSON unless noted):
  GET  /                  dashboard page (camera, arm positions, joints, action log, buttons)
  GET  /api/state         every arm: joints, end effector xyz, gripper, holding; busy; halted; speed cap
  GET  /api/frame.jpg     latest camera image (JPEG)
  GET  /api/log?since=N   action log lines after id N (tool calls, results, planner notes, safety)
  GET  /api/tools         tool names per arm
  POST /api/command       {"arm": "A", "tool": "move_to", "args": {"x": .3, "y": 0, "z": .2}}
  POST /api/task          {"task": "..."}  (empty = the scene's own task), {"llm": "mock"|"nebius"}
  POST /api/park          park every arm (also clears a stop)
  POST /api/stop          stop: refuse every new motion until /api/park or /api/resume
  POST /api/resume        clear a stop

Safety: every motion still goes through the safety guard and the 20 deg / 100 ms rate limiter.
The server listens on 127.0.0.1 by default. If you open it to the network, set YUGAM_API_TOKEN;
then every POST needs the header X-Yugam-Token.

Threads: MuJoCo (and its EGL renderer) is not thread safe, so one worker thread owns the robots
and the sim. HTTP handlers only put jobs on a queue and read cached telemetry.
"""
from __future__ import annotations

import io
import itertools
import json
import os
import queue
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlparse

import numpy as np


class Station:
    """Owns one Harness (one arm) or TeamHarness (two arms) and runs every job in one thread."""

    def __init__(self, arms: str = "arm6,arm6", seed: int = 0, limits: str = "blupe", llm: str = "mock",
                 backend: str = "sim", vision: str = "mock"):
        self.arms_arg, self.seed, self.limits, self.default_llm = arms, seed, limits, llm
        self.backend, self.vision = backend, vision
        self.jobs: queue.Queue = queue.Queue()
        self.log: deque = deque(maxlen=400)
        self._ids = itertools.count(1)
        self.busy: Optional[str] = None
        self.halted = False
        self.last_result: Optional[dict] = None
        self._state: dict = {}
        self._jpeg: Optional[bytes] = None
        self._ready = threading.Event()
        self._quit = threading.Event()
        self.error: Optional[str] = None
        self.worker = threading.Thread(target=self._run, name="yugam-station", daemon=True)

    # ------------------------------------------------------------------ public (any thread)
    def start(self, timeout: float = 120.0) -> "Station":
        self.worker.start()
        self._ready.wait(timeout)
        if self.error:
            raise RuntimeError(self.error)
        return self

    def submit(self, kind: str, **kw) -> dict:
        if kind == "stop":     # handled at once, not queued behind a running job
            self.halted = True
            self._drain()
            self.note("safety", "STOP: new motion is refused until park or resume")
            return {"ok": True, "message": "stopped; motion refused until park or resume"}
        if kind == "resume":
            self.halted = False
            self.note("safety", "resumed")
            return {"ok": True, "message": "resumed"}
        self.jobs.put((kind, kw))
        return {"ok": True, "queued": kind, "queue_length": self.jobs.qsize(), "busy": self.busy}

    def state(self) -> dict:
        return {**self._state, "busy": self.busy, "halted": self.halted, "queue_length": self.jobs.qsize(),
                "last_result": self.last_result}

    def frame_jpeg(self) -> Optional[bytes]:
        return self._jpeg

    def log_since(self, since: int = 0) -> list[dict]:
        return [x for x in list(self.log) if x["id"] > since]

    def note(self, kind: str, text: str, arm: str = "") -> None:
        self.log.append({"id": next(self._ids), "t": round(time.time(), 2), "kind": kind, "arm": arm,
                         "text": text[:400]})

    def close(self) -> None:
        self._quit.set()
        self.jobs.put(("quit", {}))
        self.worker.join(timeout=10)

    # ------------------------------------------------------------------ worker thread
    def _drain(self) -> None:
        try:
            while True:
                self.jobs.get_nowait()
        except queue.Empty:
            pass

    def _build(self) -> None:
        from .harness import build, build_team
        names = [a for a in self.arms_arg.split(",") if a]
        self.team = len(names) == 2
        if self.team:
            self.h = build_team(names, seed=self.seed, scene="sort", limits=self.limits, record=True,
                                log=True, quiet=True, task_name="serve", vision=self.vision, memory="auto")
            self.robots = dict(self.h.robots)
            self.world = self.h.world
        else:
            self.h = build(names[0], backend=self.backend, seed=self.seed, scene="sort" if self.backend == "sim"
                           else "cubes", limits=self.limits, record=self.backend == "sim", log=True, quiet=True,
                           task_name="serve", vision=self.vision if self.backend == "sim" else "off",
                           memory="auto")
            self.robots = {self.h.robot.spec.name: self.h.robot}
            self.world = getattr(self.h.robot.backend, "world", None)
        if self.world is not None and getattr(self.world, "record_camera", None):
            # keep only the newest frames: the dashboard shows live images, it does not save a video
            self.world.frames = deque(maxlen=2)
            self.world.frames_by_cam = {c: deque(maxlen=2) for c in self.world.record_cameras}
        for n, rb in self.robots.items():
            rb.halt_check = lambda: self.halted   # Robot._send refuses motion while stopped
        self._hook_log()

    def _hook_log(self) -> None:
        logs = {id(self.h.log): self.h.log}
        for lg in logs.values():
            orig = lg.event

            def event(kind, _orig=orig, **data):
                _orig(kind, **data)
                if kind == "tool":
                    res = data.get("result") or {}
                    msg = res.get("message") if isinstance(res, dict) else str(res)
                    ok = res.get("ok") if isinstance(res, dict) else None
                    self.note("tool", f"{data.get('name')}({json.dumps(data.get('args', {}), default=str)[:120]})"
                              f" -> {'ok' if ok else 'NO'}{': ' + str(msg) if msg else ''}", data.get("agent", ""))
                elif kind == "llm" and data.get("content"):
                    self.note("think", str(data["content"]), data.get("agent", ""))
                elif kind in ("message", "safety"):
                    self.note(kind, json.dumps({k: v for k, v in data.items() if k != "t"}, default=str), "")
            lg.event = event

    def _snapshot(self) -> None:
        arms = {}
        for n, rb in self.robots.items():
            try:
                s = rb.state()
            except Exception as e:  # noqa: BLE001
                arms[n] = {"error": str(e)}
                continue
            arms[n] = {"joints_deg": s["joints_deg"], "ee_xyz_m": s["tool_pos_m"],
                       "gripper_width_m": s["gripper_width_m"], "holding": s["holding"],
                       "fastest_joint_deg_per_100ms": round(rb.max_step_deg_seen, 2)}
        cap = next(iter(self.robots.values())).guard.cfg
        self._state = {"arms": arms, "scene": getattr(self.h, "scene", ""), "backend": self.backend,
                       "speed_cap": {"max_step_deg": cap.max_step_deg, "window_s": cap.step_window_s},
                       "default_task": getattr(self.h, "default_task", ""), "time": round(time.time(), 2)}
        img = None
        if self.world is not None:
            fr = list(getattr(self.world, "frames", []) or [])
            img = fr[-1] if fr else None
            if img is None and hasattr(self.world, "render"):
                img = self.world.render("front", 480, 360)
        if img is not None:
            self._jpeg = _to_jpeg(img)

    def _run(self) -> None:
        try:
            self._build()
            self._snapshot()
            self.note("info", f"station ready: {self._state.get('scene')}, limits {self.limits}")
        except Exception as e:  # noqa: BLE001
            self.error = f"could not start the station: {type(e).__name__}: {e}"
            self._ready.set()
            return
        self._ready.set()
        live = threading.Thread(target=self._live_frames, daemon=True)
        live.start()
        while not self._quit.is_set():
            try:
                kind, kw = self.jobs.get(timeout=0.25)
            except queue.Empty:
                self._snapshot()
                continue
            if kind == "quit":
                break
            self.busy = kind
            try:
                self.last_result = self._do(kind, kw)
            except Exception as e:  # noqa: BLE001
                self.last_result = {"ok": False, "message": f"{type(e).__name__}: {e}"}
            self.note("result", json.dumps(self.last_result, default=str)[:400])
            self.busy = None
            self._snapshot()
        try:
            self.h.close(save_video=False)
        except Exception:  # noqa: BLE001
            pass

    def _live_frames(self) -> None:
        """While a long job runs, keep the cached telemetry fresh from the recorded frames.
        It only reads arrays the worker writes; it never calls MuJoCo."""
        while not self._quit.is_set():
            time.sleep(0.2)
            if self.busy and self.world is not None:
                fr = list(getattr(self.world, "frames", []) or [])
                if fr:
                    self._jpeg = _to_jpeg(fr[-1])
                arms = self._state.get("arms", {})
                for n, rb in self.robots.items():
                    try:
                        s = rb.state()
                        if n in arms:
                            arms[n].update(joints_deg=s["joints_deg"], ee_xyz_m=s["tool_pos_m"],
                                           fastest_joint_deg_per_100ms=round(rb.max_step_deg_seen, 2))
                    except Exception:  # noqa: BLE001
                        pass

    def _do(self, kind: str, kw: dict) -> dict:
        if kind == "command":
            arm = kw.get("arm") or next(iter(self.robots))
            if arm not in self.robots:
                return {"ok": False, "message": f"unknown arm {arm}; arms: {list(self.robots)}"}
            tools = self.h.tools[arm] if self.team else self.h.tools
            self.note("command", f"{kw.get('tool')} {json.dumps(kw.get('args') or {})}", arm)
            res = tools.call(kw.get("tool", ""), kw.get("args") or {})
            self.note("tool", f"{kw.get('tool')} -> {'ok' if res.get('ok') else 'NO'}: {res.get('message', '')}", arm)
            return {"arm": arm, "tool": kw.get("tool"), **{k: v for k, v in res.items() if k != "trace"}}
        if kind == "park":
            self.halted = False
            out = {}
            for n, rb in self.robots.items():
                r = rb.park()
                out[n] = {"ok": r.ok, "message": r.message}
                self.note("tool", f"park -> {'ok' if r.ok else 'NO'}: {r.message}", n)
            return {"ok": all(v["ok"] for v in out.values()), "park": out}
        if kind == "task":
            return self._task(kw.get("task") or "", kw.get("llm") or self.default_llm)
        return {"ok": False, "message": f"unknown job {kind}"}

    def _task(self, task: str, llm: str) -> dict:
        from .harness import make_llm
        task = task or getattr(self.h, "default_task", "")
        if not task:
            return {"ok": False, "message": "no task given and the scene has no default task"}
        self.note("task", task)
        if self.team:
            keep = self.h.arm_tasks
            if task != self.h.default_task:
                self.h.arm_tasks = {}       # a custom task goes to both arms
            try:
                r = self.h.run(task, llm=llm, max_steps=60)
            finally:
                self.h.arm_tasks = keep
            return {"ok": bool(r.success), "success_checked_by_camera": r.success,
                    "agents": {n: a.summary for n, a in r.agents.items()}}
        r = self.h.run(task, make_llm(llm, self.h.settings), 60)
        return {"ok": bool(r.verified_success), "success_checked_by_camera": r.verified_success,
                "summary": r.summary}


def _to_jpeg(img: np.ndarray) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(buf, "JPEG", quality=80)
    return buf.getvalue()


# ---------------------------------------------------------------------------- HTTP
def make_handler(st: Station, token: Optional[str]):
    class H(BaseHTTPRequestHandler):
        server_version = "Yugam/1"

        def log_message(self, *a):   # keep the console quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, default=str).encode())

        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                return self._json(st.state())
            if u.path == "/api/frame.jpg":
                j = st.frame_jpeg()
                return self._send(200, j, "image/jpeg") if j else self._json({"ok": False}, 404)
            if u.path == "/api/log":
                since = int((parse_qs(u.query).get("since") or ["0"])[0] or 0)
                return self._json({"lines": st.log_since(since)})
            if u.path == "/api/tools":
                tools = {n: sorted(st.h.tools[n].names()) for n in st.robots} if st.team \
                    else {next(iter(st.robots)): sorted(st.h.tools.names())}
                return self._json(tools)
            return self._json({"ok": False, "message": "not found"}, 404)

        def do_POST(self):  # noqa: N802
            if token and self.headers.get("X-Yugam-Token") != token:
                return self._json({"ok": False, "message": "missing or wrong X-Yugam-Token"}, 401)
            n = int(self.headers.get("Content-Length") or 0)
            if n > 100_000:
                return self._json({"ok": False, "message": "body too large"}, 413)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._json({"ok": False, "message": "body is not JSON"}, 400)
            route = urlparse(self.path).path
            if route == "/api/command":
                if not isinstance(body.get("args", {}), dict):
                    return self._json({"ok": False, "message": "args must be an object"}, 400)
                return self._json(st.submit("command", arm=body.get("arm"), tool=body.get("tool"),
                                            args=body.get("args") or {}))
            if route == "/api/task":
                return self._json(st.submit("task", task=body.get("task", ""), llm=body.get("llm")))
            if route in ("/api/park", "/api/stop", "/api/resume"):
                return self._json(st.submit(route.rsplit("/", 1)[1]))
            return self._json({"ok": False, "message": "not found"}, 404)
    return H


def serve(arms: str = "arm6,arm6", host: str = "127.0.0.1", port: int = 8765, seed: int = 0,
          limits: str = "blupe", llm: str = "mock", backend: str = "sim", vision: str = "mock"):
    token = os.getenv("YUGAM_API_TOKEN") or None
    if host not in ("127.0.0.1", "localhost") and not token:
        print("Warning: the API is open to the network with no YUGAM_API_TOKEN. Anyone who can reach it "
              "can move the arms.")
    st = Station(arms, seed, limits, llm, backend, vision).start()
    httpd = ThreadingHTTPServer((host, port), make_handler(st, token))
    print(f"Yugam dashboard on http://{host}:{port}   (Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        st.close()


PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Yugam station</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#0f1115;--card:#181b22;--line:#2a2f3a;--text:#e8eaee;--mute:#9aa3b2;--ok:#3ecf8e;--bad:#ff6b6b;--acc:#6ea8fe}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,sans-serif}
header{display:flex;gap:12px;align-items:center;padding:14px 20px;border-bottom:1px solid var(--line)}
h1{font-size:18px;margin:0}.pill{padding:3px 10px;border-radius:99px;background:var(--card);color:var(--mute);font-size:12px}
.pill.ok{color:var(--ok)}.pill.bad{color:var(--bad)}
main{display:grid;grid-template-columns:minmax(320px,1.3fr) 1fr;gap:16px;padding:16px 20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}
.card h2{font-size:13px;margin:0 0 10px;color:var(--mute);text-transform:uppercase;letter-spacing:.06em}
img{width:100%;border-radius:8px;background:#000;display:block}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:4px 6px;border-bottom:1px solid var(--line);text-align:left}
th{color:var(--mute);font-weight:500}
button{background:var(--acc);color:#0b1020;border:0;border-radius:8px;padding:8px 14px;font-weight:600;cursor:pointer}
button.stop{background:var(--bad);color:#fff}button.alt{background:var(--line);color:var(--text)}
input,textarea,select{width:100%;background:#0c0e12;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:7px}
.row{display:flex;gap:8px;margin:8px 0}.row>*{flex:1}
#log{height:340px;overflow:auto;font:12px/1.5 ui-monospace,monospace;white-space:pre-wrap}
.k-think{color:var(--mute)}.k-safety{color:var(--bad)}.k-task{color:var(--acc)}.k-result{color:#c9a0ff}
@media(max-width:900px){main{grid-template-columns:1fr}}
</style></head><body>
<header><h1>Yugam station</h1><span class="pill" id="scene">...</span><span class="pill" id="cap">...</span>
<span class="pill" id="busy">idle</span></header>
<main>
<section>
 <div class="card"><h2>Camera</h2><img id="cam" alt="camera"></div>
 <div class="card" style="margin-top:16px"><h2>Arms</h2><table id="arms"></table></div>
</section>
<section>
 <div class="card"><h2>Control</h2>
  <div class="row"><button onclick="post('/api/task',{task:document.getElementById('task').value})">Run task</button>
   <button class="alt" onclick="post('/api/park',{})">Park arms</button>
   <button class="stop" onclick="post('/api/stop',{})">STOP</button>
   <button class="alt" onclick="post('/api/resume',{})">Resume</button></div>
  <textarea id="task" rows="2" placeholder="empty = the scene's own task"></textarea>
  <div class="row"><select id="arm"></select><input id="tool" value="move_to"></div>
  <div class="row"><input id="args" value='{"x":0.3,"y":0.0,"z":0.25}'><button onclick="cmd()">Send</button></div>
  <div id="res" style="color:var(--mute);font-size:12px"></div></div>
 <div class="card" style="margin-top:16px"><h2>Action log</h2><div id="log"></div></div>
</section></main>
<script>
let since=0;
function tok(){return localStorage.getItem('yugam_token')||''}
async function post(u,b){const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json','X-Yugam-Token':tok()},body:JSON.stringify(b)});
 document.getElementById('res').textContent=JSON.stringify(await r.json())}
function cmd(){let a;try{a=JSON.parse(document.getElementById('args').value||'{}')}catch(e){document.getElementById('res').textContent='args are not JSON';return}
 post('/api/command',{arm:document.getElementById('arm').value,tool:document.getElementById('tool').value,args:a})}
function f(v){return Array.isArray(v)?v.map(x=>(+x).toFixed(3)).join(', '):v}
async function tick(){
 try{const s=await (await fetch('/api/state')).json();
  document.getElementById('scene').textContent=s.scene+' · '+s.backend;
  const c=s.speed_cap||{};document.getElementById('cap').textContent=c.max_step_deg?('cap '+c.max_step_deg+' deg / '+(c.window_s*1000)+' ms'):'no speed cap';
  const b=document.getElementById('busy');b.textContent=s.halted?'STOPPED':(s.busy?('busy: '+s.busy):'idle');b.className='pill '+(s.halted?'bad':(s.busy?'':'ok'));
  const arms=s.arms||{};const sel=document.getElementById('arm');
  if(sel.options.length!==Object.keys(arms).length){sel.innerHTML=Object.keys(arms).map(n=>`<option>${n}</option>`).join('')}
  if(!document.getElementById('task').value&&s.default_task)document.getElementById('task').placeholder=s.default_task;
  document.getElementById('arms').innerHTML='<tr><th>arm</th><th>end effector xyz (m)</th><th>gripper</th><th>holding</th><th>fastest deg/100ms</th></tr>'+
   Object.entries(arms).map(([n,a])=>`<tr><td>${n}</td><td>${f(a.ee_xyz_m)}</td><td>${a.gripper_width_m}</td><td>${a.holding||'-'}</td><td>${a.fastest_joint_deg_per_100ms}</td></tr>`+
   `<tr><td></td><td colspan=4 style="color:var(--mute)">joints ${f(a.joints_deg)}</td></tr>`).join('');
 }catch(e){}
 try{const l=await (await fetch('/api/log?since='+since)).json();const box=document.getElementById('log');
  for(const x of l.lines){since=x.id;const d=document.createElement('div');d.className='k-'+x.kind;
   d.textContent=(x.arm?'['+x.arm+'] ':'')+x.kind+': '+x.text;box.appendChild(d)}
  if(l.lines.length)box.scrollTop=box.scrollHeight}catch(e){}
 document.getElementById('cam').src='/api/frame.jpg?'+Date.now();
}
setInterval(tick,400);tick();
</script></body></html>
"""
