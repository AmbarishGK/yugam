"""Reasoning memory: step records, beliefs, lessons, self-review, and the dataset export."""
import json

import pytest

from yugam.config import Settings
from yugam.llm.client import AssistantTurn
from yugam.memory import Memory
from yugam.reasoning import ReasoningMemory

CELL_TASK = ("Move the red part from station 1 to station 2: A picks it from the infeed conveyor and hands it "
             "to B, and B loads it into the fixture.")


@pytest.fixture(scope="module")
def two_runs(tmp_path_factory):
    """Run 1 slips (chaos 1.0) and writes a lesson; run 2 reads it and grasps firmly."""
    from yugam.harness import build_team
    root = tmp_path_factory.mktemp("reasoning")
    settings = Settings.from_env()
    settings.runs_dir = str(root / "runs")
    mem_file = str(root / "memory.json")
    out = []
    for run in (1, 2):
        h = build_team(seed=1, chaos_drop=1.0, record=False, quiet=True, memory=mem_file, scene="cell",
                       reasoning=True, settings=settings, task_name=f"learn{run}")
        res = h.run(CELL_TASK)
        h.close(save_video=False)
        out.append((res, h.last_review, h.memory.reasoning))
    return out, mem_file, settings.runs_dir


def test_run1_learns_a_lesson_from_the_slip(two_runs):
    res1, rev1, rm1 = two_runs[0][0]
    assert res1.success
    assert rev1["surprises"], "the slip should be a surprise"
    assert any("grip=firm" in x for x in rev1["new_lessons"])
    picks = [s for s in rm1.steps if s["tool"] == "pick"]
    assert picks[0]["args"]["grip"] == "normal" and picks[0]["surprise"]
    assert picks[0]["why"] and picks[0]["expect"] and picks[0]["state_before"] and picks[0]["state"]


def test_run2_uses_the_lesson_and_confidence_rises(two_runs):
    runs, mem_file, _ = two_runs
    res2, rev2, rm2 = runs[1]
    assert res2.success
    assert not rev2["surprises"], "a firm grip stops the slip"
    picks = [s for s in rm2.steps if s["tool"] == "pick"]
    assert len(picks) == 1 and picks[0]["args"]["grip"] == "firm"
    assert "lesson" in picks[0]["why"].lower()
    assert rev2["confirmed"] and rev2["lessons_used"]
    data = json.loads(open(mem_file).read())
    les = next(x for x in data["lessons"] if x["key"] == "grasp red_cube")
    assert les["confidence"] > 0.5 and les["worked"] >= 1
    assert len(data["runs"]) == 2 and len(data["reviews"]) == 2


def test_step_records_saved_with_frames(two_runs):
    _, _, runs_dir = two_runs
    from pathlib import Path
    files = sorted(Path(runs_dir).glob("*/reasoning/steps.jsonl"))
    assert len(files) == 2
    steps = [json.loads(x) for x in files[0].read_text().splitlines()]
    pick = next(s for s in steps if s["tool"] == "pick")
    assert pick["args"]["object_name"] == "red_part"          # saved in the names the agents see
    assert (files[0].parent / pick["frame"]).exists()


def test_export_dataset(two_runs, tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    from yugam.dataset import export
    _, _, runs_dir = two_runs
    info = export(runs_dir, str(tmp_path / "ds"))
    assert info["episodes"] == 4 and info["frames"] > 10
    meta = json.loads((tmp_path / "ds" / "meta" / "info.json").read_text())
    assert meta["codebase_version"] == "v2.1" and "reasoning.thought" in meta["features"]
    rows = pq.read_table(tmp_path / "ds" / "data" / "chunk-000" / "episode_000000.parquet").to_pylist()
    assert any(r["reasoning.surprise"] for r in rows)
    assert all(len(r["observation.state"]) == len(r["action"]) for r in rows)
    assert (tmp_path / "ds" / "meta" / "episodes_stats.jsonl").exists()


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_beliefs_decay_conflict_and_not_seen():
    c = Clock()
    m = Memory(clock=c)
    rm = ReasoningMemory(m)
    m.reasoning = rm
    m.observe("A", [{"name": "red_cube", "position_m": [0.3, 0.0, 0.02]}])
    assert rm.belief("red_cube")["confidence"] >= 0.85
    c.t = 60.0
    old = rm.belief("red_cube")
    assert old["confidence"] < 0.6 and "look again" in old["advice"]
    c.t = 61.0
    m.observe("B", [{"name": "red_cube", "position_m": [0.3, 0.0, 0.02]}])
    assert rm.belief("red_cube")["confidence"] > 0.8
    c.t = 62.0
    m.observe("B", [{"name": "red_cube", "position_m": [0.4, 0.1, 0.02]}])   # moved, nobody touched it
    b = rm.belief("red_cube")
    assert b["confidence"] <= 0.5 and "disagree" in b["source"]
    rm.not_seen(["red_cube"])
    assert rm.belief("red_cube")["confidence"] <= 0.25
    assert rm.belief("green_cube")["confidence"] == 0.0


def test_tools_why_and_lessons():
    from yugam.agent.tools import ToolRegistry, _obj
    from yugam.reasoning import add_reasoning_tools
    m = Memory()
    rm = ReasoningMemory(m)
    m.reasoning = rm
    reg = ToolRegistry()
    reg.add("pick", "pick", _obj({"object_name": {"type": "string"}}),
            lambda object_name, grip="normal": {"ok": False, "message": "grasp failed: gripper is empty after lifting"})
    add_reasoning_tools(reg, "A", rm)
    reg.thought = "The red cube is closest, so I pick it first."
    reg.call("pick", {"object_name": "red_cube"})
    why = reg.call("why_did_i", {"tool": "pick"})
    assert "closest" in why["steps"][0] and "SURPRISE" in why["steps"][0]
    rev = rm.review("pick the red cube", False)
    assert rev["new_lessons"]
    les = reg.call("lessons_for", {"object_name": "red_cube", "action": "grasp"})
    assert les["lessons"][0]["advice"] == {"grip": "firm"}
    assert reg.call("lessons_for", {"object_name": "blue_tray"})["lessons"] == []
    assert reg.call("what_do_i_believe", {"object_name": "red_cube"})["ok"]


def test_model_self_review_with_fake_client():
    class Fake:
        def chat(self, messages, tools=None):
            assert "reviewing your own work" in messages[0]["content"]
            return AssistantTurn(content='{"lessons": [{"key": "place red_cube", '
                                         '"text": "Look at the tray before placing."}]}')
    m = Memory()
    rm = ReasoningMemory(m)
    rm.record_step("A", "place", {"target": "blue_tray"}, {"ok": True, "message": "placed"}, "tray is free")
    rev = rm.review("task", True, llm=Fake())
    assert "Look at the tray before placing." in rev["new_lessons"]
    assert next(x for x in rm.lessons if x["key"] == "place red_cube")["confidence"] == 0.4


def test_memory_save_keeps_lessons_when_reasoning_is_off(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"runs": [], "lessons": [{"key": "k", "text": "t", "confidence": 0.5}]}))
    m = Memory(str(path))
    m.end_run("task", True, ["A"])
    data = json.loads(path.read_text())
    assert data["lessons"][0]["key"] == "k" and len(data["runs"]) == 1


def test_firm_grip_is_checked():
    from yugam.skills.manipulation import Skills
    assert "normal or firm" in Skills._set_grip(object.__new__(Skills), "tight")
