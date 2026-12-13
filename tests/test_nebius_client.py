"""Runs the real NebiusClient code against a fake OpenAI endpoint (no network, no key).

The fake answers with the moves of the mock planners, in the OpenAI response shape,
so this checks the tool call plumbing a real Nebius model goes through.
"""
import json
from types import SimpleNamespace as NS

from yugam.config import Settings
from yugam.harness import build_team
from yugam.llm.client import NebiusClient
from yugam.llm.mock_team import MockGiver, MockReceiver


class FakeCompletions:
    def __init__(self, planner, native=True):
        self.planner, self.native, self.n = planner, native, 0
        self.seen = []

    def create(self, **kw):
        self.seen.append(kw)
        if not self.native and "tools" in kw:
            raise RuntimeError("this model does not support tools")
        msgs = kw["messages"]
        if not self.native:   # turn the text protocol back into OpenAI tool messages for the mock
            msgs = [m for m in msgs]
            last = msgs[-1]
            if last["role"] == "user" and last["content"].startswith("Result of"):
                msgs[-1] = {"role": "tool", "content": last["content"].split(": ", 1)[1]}
        turn = self.planner.chat(msgs, kw.get("tools"))
        self.n += 1
        if self.native:
            tcs = [NS(id=f"call_{self.n}_{i}", function=NS(name=c.name, arguments=json.dumps(c.args)))
                   for i, c in enumerate(turn.tool_calls)]
            msg = NS(content=turn.content, tool_calls=tcs)
        else:
            c = turn.tool_calls[0]
            msg = NS(content="<think>ok</think>" + json.dumps({"tool": c.name, "args": c.args}), tool_calls=None)
        return NS(choices=[NS(message=msg)], usage=NS(prompt_tokens=10, completion_tokens=5))


def fake_client(planner, native=True):
    c = NebiusClient(Settings(api_key="test-key-not-real"))
    c.client = NS(chat=NS(completions=FakeCompletions(planner, native)))
    return c


def run(native):
    h = build_team(("arm6", "arm6"), seed=1, quiet=True, log=False, record=False)
    llms = {"A": fake_client(MockGiver("A", "B"), native), "B": fake_client(MockReceiver("B", "A"), native)}
    r = h.team(llms).run("Hand the red cube from A to B, and B puts it on the blue tray.")
    h.close(save_video=False)
    return r, llms


def test_native_tool_calls_through_nebius_client():
    r, llms = run(native=True)
    assert r.success is True
    first = llms["A"].client.chat.completions.seen[0]
    assert first["tools"] and "send_message" in json.dumps(first["tools"])
    assert "team of robot arms" in first["messages"][0]["content"]
    assert r.agents["A"].llm_tokens["prompt_tokens"] > 0


def test_text_fallback_when_model_has_no_tools():
    r, llms = run(native=False)
    assert r.success is True
    assert llms["A"].native_tools is False
