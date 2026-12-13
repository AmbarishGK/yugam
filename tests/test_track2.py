"""Track 2: BluPe speed cap, bin sorting, BluPe dry run backend, dashboard API, ACT demo recorder."""
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from yugam.safety.guard import Box
from yugam.safety.limits import LimitError, RateLimiter


def test_rate_limiter_keeps_every_window_under_the_cap():
    path = np.linspace(0, np.pi, 10)[:, None] * np.ones((1, 5))   # far too fast on purpose
    lim = RateLimiter(20.0, 0.1)
    assert lim.max_window_deg(path, 0.02, np.zeros(5)) > 20
    out = lim.limit_path(path, 0.02, np.zeros(5))
    assert len(out) > len(path)
    assert lim.max_window_deg(out, 0.02, np.zeros(5)) <= 20.0
    assert np.allclose(out[-1], path[-1])            # same end point, only slower


def test_rate_limiter_refuses_a_path_outside_the_workspace():
    box = Box("ws", (-1, -1, 0.0), (1, 1, 1))
    lim = RateLimiter(20.0, 0.1, tcp_fn=lambda q: np.array([0.2, 0.0, q[0]]), workspace=box)
    with pytest.raises(LimitError):
        lim.limit_path(np.array([[0.1], [-0.05]]), 0.02, np.array([0.2]))


def test_blupe_limits_on_a_sim_arm_and_park():
    from yugam.harness import build
    h = build("so101", scene="sort", limits="blupe", record=False, log=False, quiet=True, memory="off")
    try:
        r = h.robot.move_to((0.18, 0.05, 0.07))
        assert r.ok, r.message
        assert 0 < h.robot.max_step_deg_seen <= 20.0
        assert h.robot.park().ok
        h.robot.halt_check = lambda: True
        stopped = h.robot.move_to((0.18, -0.05, 0.07))
        assert not stopped.ok and "stopped by the operator" in " ".join(stopped.reasons)
    finally:
        h.close(save_video=False)


def test_so101_sorts_parts_into_bins_and_parks():
    from yugam.harness import build, make_llm
    h = build("so101", seed=0, scene="sort", limits="blupe", record=False, log=False, quiet=True, memory="off")
    try:
        assert "park" in h.default_task
        r = h.run(h.default_task, make_llm("mock", h.settings), 60)
        assert r.verified_success, r.summary
        assert np.allclose(h.robot.joints(), h.robot.spec.home_q(), atol=0.02)   # parked
    finally:
        h.close(save_video=False)


def test_two_arms_side_by_side_sort():
    from yugam.harness import build_team
    th = build_team(("arm6", "arm6"), seed=0, scene="sort", limits="blupe", record=False, log=False,
                    quiet=True, memory="off")
    try:
        assert set(th.arm_tasks) == {"A", "B"} and "red part" in th.arm_tasks["A"]
        r = th.run(th.default_task, "mock", max_steps=60)
        assert r.success
        assert all(rb.max_step_deg_seen <= 20.0 for rb in th.robots.values())
    finally:
        th.close(save_video=False)


def test_skipped_step_is_not_a_verified_success():
    from yugam.harness import build, make_llm
    h = build("arm6", seed=0, record=False, log=False, quiet=True, memory="off")
    try:
        r = h.run("put the red cube on the blue tray and put the orange cube on the blue tray",
                  make_llm("mock", h.settings), 40)
        assert r.verified_success is not True   # there is no orange cube, so that step was skipped
    finally:
        h.close(save_video=False)


def test_blupe_dry_run_has_no_cap_breaches(tmp_path):
    from yugam.robot.blupe import dry_run_check
    log = tmp_path / "cmds.jsonl"
    rep = dry_run_check("so101", str(log))
    assert rep["park_ok"] and all(m["ok"] for m in rep["moves"])
    assert rep["cap_breaches"] == 0 and 0 < rep["worst_deg_per_100ms"] <= 20.0
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert any(r["cmd"] == "gripper" for r in rows) and any(r["cmd"] == "joints" for r in rows)


def test_blupe_arm_refuses_a_fast_path_and_remote_is_not_guessed(monkeypatch):
    from yugam.robot.blupe import BluPeArm, BluPeNotReady, BluPeRemoteTransport
    from yugam.robot.spec import load_arm
    be = BluPeArm(load_arm("so101"))
    with pytest.raises(RuntimeError, match="refused"):
        be.follow_joint_path(np.array([be.get_joints() + 0.6]), 0.02)
    assert be.tr.sent == []                              # nothing was sent
    monkeypatch.delenv("BLUPE_URL", raising=False)
    with pytest.raises(BluPeNotReady):
        BluPeRemoteTransport()
    monkeypatch.setenv("BLUPE_URL", "http://example.invalid")
    with pytest.raises(BluPeNotReady):
        BluPeRemoteTransport().connect()


@pytest.fixture
def api(monkeypatch):
    from http.server import ThreadingHTTPServer

    from yugam.server import Station, make_handler
    st = Station("so101", 0, backend="blupe").start()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(st, "secret"))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield st, base
    httpd.shutdown()
    st.close()


def _get(url):
    return urllib.request.urlopen(url, timeout=10).read()


def _post(url, body, token="secret"):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "X-Yugam-Token": token})
    return json.loads(urllib.request.urlopen(req, timeout=10).read())


def _wait_idle(st, n=100):
    import time
    for _ in range(n):
        if not st.busy and st.jobs.qsize() == 0:
            return
        time.sleep(0.05)


def test_dashboard_api(api):
    st, base = api
    assert b"Yugam station" in _get(base + "/")
    s = json.loads(_get(base + "/api/state"))
    assert s["speed_cap"]["max_step_deg"] == 20.0 and "so101" in s["arms"]
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(base + "/api/park", {}, token="wrong")
    assert e.value.code == 401
    assert _post(base + "/api/command", {"tool": "move_to", "args": {"x": 0.18, "y": 0.0, "z": 0.08}})["ok"]
    _wait_idle(st)
    assert st.state()["last_result"]["ok"]
    assert _post(base + "/api/stop", {})["ok"]
    _post(base + "/api/command", {"tool": "move_to", "args": {"x": 0.18, "y": 0.04, "z": 0.08}})
    _wait_idle(st)
    assert st.state()["last_result"]["ok"] is False      # stopped: motion refused
    _post(base + "/api/park", {})
    _wait_idle(st)
    assert st.state()["last_result"]["ok"] and not st.halted
    lines = json.loads(_get(base + "/api/log?since=0"))["lines"]
    assert any(x["kind"] == "safety" for x in lines) and any("move_to" in x["text"] for x in lines)


def test_record_demos_for_act(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    from yugam.demos import record
    rep = record(str(tmp_path / "demos"), episodes=1, arms="so101", fps=5, chaos=0.0)
    assert rep["episodes"] == 1 and rep["frames"] > 20
    t = pq.read_table(tmp_path / "demos" / "data" / "chunk-000" / "episode_000000.parquet").to_pydict()
    assert t["next.done"][-1] and not t["next.done"][0]
    assert t["action"][0] == t["observation.state"][1]   # action = next state
    assert len(t["observation.state"][0]) == 6            # 5 joints + gripper
    info = json.loads((tmp_path / "demos" / "meta" / "info.json").read_text())
    assert info["features"]["label.recovery"]["dtype"] == "bool"
