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
