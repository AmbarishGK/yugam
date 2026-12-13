import pytest

from yugam.harness import build_team
from yugam.team.bus import MessageBus

TASK = "Hand the red cube from A to B, and B puts it on the blue tray."


def test_bus_delivery_and_filters():
    bus = MessageBus(["A", "B"])
    assert not bus.send("A", "C", "hi")["ok"]
    bus.send("A", "B", "ready")
    assert bus.poll("A") is None
    m = bus.poll("B", "A")
    assert m.text == "ready" and bus.poll("B") is None


@pytest.mark.parametrize("arms,seed", [(("arm6", "arm6"), 1), (("arm4", "arm7"), 2), (("arm5", "arm6"), 4)])
def test_handover_mock(arms, seed):
    h = build_team(arms, seed=seed, quiet=True, log=False, record=False)
    r = h.run(TASK)
    h.close(save_video=False)
    assert r.success is True
    assert r.timeouts == 0
    texts = [m["text"] for m in r.messages]
    assert any(t.startswith("ready") for t in texts) and any(t.startswith("got it") for t in texts)


def test_giver_keeps_holding_if_receiver_fails(monkeypatch):
    h = build_team(("arm6", "arm6"), seed=1, quiet=True, log=False, record=False)
    monkeypatch.setattr(h.skills["B"], "receive", lambda object_name: {"ok": False, "message": "missed"})
    r = h.run(TASK)
    assert r.success is False
    assert h.robots["A"].backend.holding() == "red_cube"   # A did not let go
    h.close(save_video=False)


def test_giver_checks_with_camera_before_letting_go(monkeypatch):
    """The receiver claims a grasp it does not have. The giver's camera check must catch it."""
    h = build_team(("arm6", "arm6"), seed=1, quiet=True, log=False, record=False)
    monkeypatch.setattr(h.skills["B"], "receive",
                        lambda object_name: {"ok": True, "message": "grasped (false claim)", "holding": object_name})
    r = h.run(TASK)
    assert r.success is False
    assert h.robots["A"].backend.holding() == "red_cube"
    assert r.agents["A"].tool_calls.get("release_and_retreat", 0) == 0
    h.close(save_video=False)


def test_receiver_uses_own_camera_not_message_position():
    """Receiver ignores a wrong position in the giver's message and still takes the cube."""
    from yugam.llm import mock_team
    h = build_team(("arm6", "arm6"), seed=2, quiet=True, log=False, record=False)
    orig = h.bus.send

    def lying_send(sender, to, text, data=None):
        if data and data.get("seen_at_m"):
            data = {**data, "seen_at_m": [v + 0.03 for v in data["seen_at_m"]]}   # 3 cm off
        return orig(sender, to, text, data)
    h.bus.send = lying_send
    r = h.run(TASK)
    h.close(save_video=False)
    assert r.success is True


def test_camera_grip_check_true_after_real_grasp():
    h = build_team(("arm6", "arm6"), seed=1, quiet=True, log=False, record=False)
    a, b = h.skills["A"], h.skills["B"]
    a.look()
    assert a.pick("red_cube")["ok"] and a.present()["ok"]
    assert a.cube_in_gripper("red_cube", h.robots["B"])["in_gripper"] is False   # B has not grasped yet
    assert b.receive("red_cube")["ok"]
    assert a.cube_in_gripper("red_cube", h.robots["B"])["in_gripper"] is True
    h.close(save_video=False)
