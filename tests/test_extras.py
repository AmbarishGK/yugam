"""Vision second look, recovery after a dropped cube, demo video and preflight."""
import numpy as np
import pytest

from yugam.harness import build, build_team, make_llm
from yugam.perception.vlm import MockVLM

TASK = "Hand the red cube from A to B, and B puts it on the blue tray."


class SaysNo(MockVLM):
    """A vision model that never agrees."""
    def check(self, frame, statement, truth=None, around=None):
        return {"true": False, "confidence": 0.9, "reason": "I do not see it", "by": "test"}


def test_vision_second_look_agrees_after_real_grasp():
    h = build_team(("arm6", "arm6"), seed=1, quiet=True, log=False, record=False, vision="mock")
    a, b = h.skills["A"], h.skills["B"]
    a.look()
    assert a.pick("red_cube")["ok"] and a.present()["ok"] and b.receive("red_cube")["ok"]
    r = a.cube_in_gripper("red_cube", h.robots["B"])
    assert r["camera_geometry_ok"] and r["vision_check"]["true"] and r["in_gripper"]
    h.close(save_video=False)


def test_giver_keeps_holding_when_vision_says_no():
    h = build_team(("arm6", "arm6"), seed=1, quiet=True, log=False, record=False, vision="mock")
    h.skills["A"].vlm = SaysNo()
    r = h.run(TASK)
    h.close(save_video=False)
    assert r.success is False
    assert h.robots["A"].backend.holding() == "red_cube"          # A did not let go
    assert r.agents["A"].tool_calls.get("release_and_retreat", 0) == 0


@pytest.mark.parametrize("seed", [2, 5])
def test_handover_recovers_after_dropped_cube(seed):
    h = build_team(("arm6", "arm6"), seed=seed, quiet=True, log=False, record=False, chaos_drop=1.0)
    r = h.run(TASK)
    h.close(save_video=False)
    calls = sum(ag.tool_calls.get("diagnose", 0) for ag in r.agents.values())
    assert calls >= 1          # the cube really slipped and an arm asked where it went
    assert r.success is True


def test_single_arm_recovers_after_dropped_cube():
    h = build("arm6", seed=2, quiet=True, log=False, record=False, chaos_drop=1.0, vision="mock")
    r = h.run("put the red cube on the blue tray", make_llm("mock", h.settings))
    h.close(save_video=False)
    assert r.verified_success is True


def test_demo_video_compose(tmp_path):
    from yugam.video import compose
    main = [np.zeros((480, 640, 3), np.uint8)] * 4
    side = [np.zeros((480, 640, 3), np.uint8)] * 4
    caps = [(0, '[A] [tool] pick({"object_name": "red_cube"})'), (1, '[A] [msg] A -> B: "ready"'),
            (2, '[A]    -> {"ok": true, "message": "picked"}')]
    out = compose(main, side, caps, str(tmp_path / "demo"), title="t", subtitle="s", arms=["A", "B"],
                  result_text="SUCCESS", success=True, fps=10, hold_s=0.2)
    assert out.endswith((".mp4", ".gif"))


def test_preflight_offline_runs():
    from yugam.preflight import Report, check_python
    r = Report()
    check_python(r)
    assert not r.failed
