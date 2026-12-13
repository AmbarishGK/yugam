"""Shared scene memory and memory of earlier runs."""
import json

from yugam.harness import build, build_team, make_llm
from yugam.memory import Memory

TASK = "Hand the red cube from A to B, and B puts it on the blue tray."


def test_memory_unit(tmp_path):
    t = [0.0]
    m = Memory(str(tmp_path / "mem.json"), clock=lambda: t[0])
    m.observe("A", [{"name": "red_cube", "position_m": [0.2, 0.0, 0.02]}], "overhead")
    t[0] = 3.0
    m.set_holders({"A": "red_cube", "B": None}, {"A": [0.3, 0.0, 0.2]})
    r = m.where_was("red_cube")
    assert r["held_by"] == "A" and r["last_seen_m"] == [0.3, 0.0, 0.2]
    m.record("A", "pick", {"object_name": "red_cube"}, {"ok": False, "message": "slipped"})
    m.record("A", "pick", {"object_name": "red_cube"}, {"ok": True, "message": "picked"})
    lf = m.last_failure()
    assert lf["fixed_later"] and "slipped" in lf["why"]
    assert not m.where_was("blue_cube")["ok"]
    m.end_run("task", True, ["A"], "test")
    m2 = Memory(str(tmp_path / "mem.json"))
    assert m2.past and m2.past[-1]["success"] is True
    assert "pick failed" in m2.prompt_brief()
    assert m2.where_was("red_cube").get("from_earlier_run")     # recalled from the earlier run


def test_broken_memory_file_does_not_stop_a_run(tmp_path):
    p = tmp_path / "mem.json"
    p.write_text("{not json")
    assert Memory(str(p)).past == []


def test_team_remembers_across_runs(tmp_path):
    path = str(tmp_path / "memory.json")
    h = build_team(("arm6", "arm6"), seed=1, quiet=True, log=False, record=False, memory=path)
    r = h.run(TASK)
    h.close(save_video=False)
    assert r.success is True
    assert r.agents["B"].tool_calls.get("recall", 0) == 1
    runs = json.load(open(path))["runs"]
    cube = runs[-1]["final_objects"]["red_cube"]
    tray = runs[-1]["final_objects"]["blue_tray"]
    assert abs(cube[0] - tray[0]) < 0.06 and abs(cube[1] - tray[1]) < 0.06   # it remembers the cube on the tray

    h2 = build_team(("arm6", "arm6"), seed=2, quiet=True, log=False, record=False, memory=path)
    assert len(h2.memory.past) == 1
    assert "MEMORY from earlier runs" in h2.team({"A": None, "B": None}).agents["A"].system_prompt()
    r2 = h2.run(TASK)
    h2.close(save_video=False)
    assert r2.success is True and len(json.load(open(path))["runs"]) == 2


def test_look_reports_objects_it_cannot_see_now():
    h = build_team(("arm6", "arm6"), seed=1, quiet=True, log=False, record=False, memory="off")
    look = h.tools["A"].tools["look"].fn
    look()
    h.memory.observe("B", [{"name": "lost_cube", "position_m": [0.1, 0.1, 0.02]}], "test")
    r = look()
    hidden = {o["name"] for o in r.get("not_seen_now_but_remembered", [])}
    assert "lost_cube" in hidden
    h.close(save_video=False)


def test_single_arm_memory(tmp_path):
    path = str(tmp_path / "m.json")
    h = build("arm6", seed=2, quiet=True, log=False, record=False, chaos_drop=1.0, memory=path)
    r = h.run("put the red cube on the blue tray", make_llm("mock", h.settings))
    h.close(save_video=False)
    assert r.verified_success is True
    run = json.load(open(path))["runs"][-1]
    assert run["failures"] >= 1 and run["lessons"]     # the slip and how it was fixed are remembered
