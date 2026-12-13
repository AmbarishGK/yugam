"""Cosmos 3 Reasoner vision backend, tested against a small fake OpenAI compatible server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from yugam.config import Settings
from yugam.harness import CELL_TASK, build_team, make_vision
from yugam.perception.vlm import CosmosVLM, parse_reasoner_answer


def test_parse_reasoner_answer():
    assert parse_reasoner_answer("<think>\nI see it.\n</think>\n\n<answer>\nYes\n</answer>")["true"] is True
    assert parse_reasoner_answer("<think>empty</think><answer>no, it is gone</answer>")["true"] is False
    assert parse_reasoner_answer('<answer>{"true": true, "reason": "held"}</answer>')["true"] is True
    assert parse_reasoner_answer("yes")["true"] is True
    assert parse_reasoner_answer("<think>hmm")["true"] is None
    assert parse_reasoner_answer("<think>The part is between the fingers.</think><answer>yes</answer>")[
        "reason"].startswith("The part")


class _Fake(BaseHTTPRequestHandler):
    answer = "yes"
    seen = []

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Fake.seen.append(req)
        text = f"<think>\nI look at the gripper.\n</think>\n\n<answer>\n{_Fake.answer}\n</answer>"
        self._send({"id": "x", "object": "chat.completion", "created": 0, "model": req["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    def log_message(self, *a):
        pass


@pytest.fixture
def fake_cosmos():
    srv = HTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Fake.seen.clear()
    _Fake.answer = "yes"
    s = Settings()
    s.cosmos_base_url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    yield s
    srv.shutdown()


def test_cosmos_off_unless_set_up():
    with pytest.raises(RuntimeError, match="Cosmos is not set up"):
        make_vision("cosmos", Settings())


def test_cosmos_check_sends_image_and_reads_answer(fake_cosmos):
    from yugam.robot.sim_mujoco import MujocoArm
    from yugam.robot.spec import load_arm
    be = MujocoArm(load_arm("arm6"), record_camera=None)
    frame = be.read_camera("front")
    be.close()
    v = make_vision("cosmos", fake_cosmos)
    assert isinstance(v, CosmosVLM) and v.label == "cosmos:nvidia/cosmos3-nano-reasoner"
    r = v.check(frame, "a red part is on the table")
    assert r["true"] and r["reason"].startswith("I look")
    req = _Fake.seen[-1]
    assert req["model"] == "nvidia/cosmos3-nano-reasoner"
    parts = req["messages"][0]["content"]
    assert any(p["type"] == "image_url" and p["image_url"]["url"].startswith("data:image") for p in parts)
    _Fake.answer = "no"
    assert v.check(frame, "a red part is on the table")["true"] is False


def test_cell_handover_with_cosmos_second_look(fake_cosmos):
    h = build_team(("arm6", "arm6"), seed=1, quiet=True, log=False, record=False, vision="cosmos",
                   settings=fake_cosmos, scene="cell", memory="off")
    out = h.run(CELL_TASK)
    assert out.success is True
    assert _Fake.seen, "the giver should ask Cosmos before it lets go"
