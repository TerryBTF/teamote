"""Offline tests: guardrails, rule planner on every sim scenario, Gemini message plumbing (fake client)."""

import pytest
from google.genai import types

from kitchen_agent import agent
from kitchen_agent.perception import SimPerception
from kitchen_agent.planner import GeminiPlanner, RulePlanner, parse_request
from kitchen_agent.robot import SimRobot
from kitchen_agent.tools import ToolBox, ToolCall
from kitchen_agent.voice import AutoConfirmer
from kitchen_agent.world import make_world


class QuietSpeaker:
    def __init__(self):
        self.lines = []

    def say(self, text):
        self.lines.append(text)
        return {"ok": True, "spoken": False}


def make(scenario="normal", answer=True, seed=1):
    w = make_world(scenario, seed)
    tb = ToolBox(robot=SimRobot(w), perception=SimPerception(w), speaker=QuietSpeaker(),
                 confirmer=AutoConfirmer(answer))
    return w, tb


# ---------------------------------------------------------------- guardrails
def test_no_motion_before_confirm():
    w, tb = make()
    r = tb.call(ToolCall("pick", {"item": "sugar"}))
    assert not r["ok"] and "confirm" in r["error"]
    assert w.supplies["sugar"] == 5


def test_stop_blocks_motion():
    w, tb = make()
    tb.call(ToolCall("ask_confirm", {"question": "ok?"}))
    tb.stop_event.set()
    r = tb.call(ToolCall("pick", {"item": "sugar"}))
    assert r.get("stopped") and w.supplies["sugar"] == 5


def test_success_requires_look_after_motion():
    _, tb = make()
    tb.call(ToolCall("ask_confirm", {"question": "ok?"}))
    tb.call(ToolCall("pick", {"item": "sugar"}))
    tb.call(ToolCall("place_into", {"target": "cup"}))
    assert not tb.call(ToolCall("finish", {"success": True, "summary": "x"}))["ok"]
    tb.call(ToolCall("look", {}))
    assert tb.call(ToolCall("finish", {"success": True, "summary": "x"}))["ok"] and tb.done


def test_attempt_cap_and_bad_args():
    _, tb = make("no_black_tea")
    tb.call(ToolCall("ask_confirm", {"question": "ok?"}))
    for _ in range(3):
        tb.call(ToolCall("pick", {"item": "black_tea"}))
    assert "refused" in tb.call(ToolCall("pick", {"item": "black_tea"}))["error"]
    assert not tb.call(ToolCall("pick", {"item": "coffee"}))["ok"]
    assert not tb.call(ToolCall("fly", {}))["ok"]


# ---------------------------------------------------------------- request parsing
@pytest.mark.parametrize("text,want", [
    ("Make me a cup of black tea, no sugar.", {"black_tea": 1}),
    ("Make me black tea with one sugar cube.", {"black_tea": 1, "sugar": 1}),
    ("Make me green tea with two sugar cubes.", {"green_tea": 1, "sugar": 2}),
    ("green tea with sugar", {"green_tea": 1, "sugar": 1}),
])
def test_parse_request(text, want):
    assert dict(parse_request(text)) == want


# ---------------------------------------------------------------- rule planner end to end
REQ = "Make me black tea with one sugar cube."


@pytest.mark.parametrize("scenario,success,mug", [
    ("normal", True, ["black_tea", "sugar"]),
    ("cup_has_tea", True, ["black_tea", "sugar"]),      # adds only the sugar
    ("no_black_tea", True, ["green_tea", "sugar"]),     # offers green tea, user says yes
    ("no_cup", False, []),
    ("cup_tipped", False, []),
    ("flaky_grasp", True, ["black_tea", "sugar"]),
])
def test_rule_planner_scenarios(scenario, success, mug):
    w, tb = make(scenario)
    out = agent.run(REQ, RulePlanner(), tb, verbose=False)
    assert out.success is success
    assert sorted(w.cup_contents) == sorted(mug)
    assert w.holding is None


def test_user_declines():
    w, tb = make(answer=False)
    out = agent.run(REQ, RulePlanner(), tb, verbose=False)
    assert out.success is False and w.cup_contents == []


def test_trace_written(tmp_path):
    _, tb = make()
    agent.run(REQ, RulePlanner(), tb, run_dir=tmp_path / "run", verbose=False)
    lines = (tmp_path / "run" / "trace.jsonl").read_text().splitlines()
    assert '"event": "request"' in lines[0] and '"event": "outcome"' in lines[-1]


# ---------------------------------------------------------------- Gemini plumbing with a fake client
def _resp(*parts):
    return types.GenerateContentResponse(candidates=[
        types.Candidate(content=types.Content(role="model", parts=list(parts)))])


def _fc(name, id_, **args):
    return types.Part(function_call=types.FunctionCall(name=name, args=args, id=id_))


class FakeModels:
    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    def generate_content(self, model, contents, config):
        self.seen.append(list(contents))
        return self.script.pop(0)


class FakeClient:
    def __init__(self, script):
        self.models = FakeModels(script)


def test_gemini_planner_roundtrip():
    script = [
        _resp(types.Part.from_text(text="Let me look first."), _fc("look", "c1")),
        _resp(_fc("ask_confirm", "c2", question="Sugar into your mug?")),
        _resp(_fc("pick", "c3", item="sugar"), _fc("place_into", "c4", target="cup")),
        _resp(_fc("look", "c5")),
        _resp(_fc("say", "c6", text="Done."), _fc("finish", "c7", success=True, summary="sugar added")),
    ]
    client = FakeClient(script)
    w, tb = make()
    out = agent.run("one sugar please", GeminiPlanner(client), tb, verbose=False)
    assert out.success and w.cup_contents == ["sugar"]
    # second request must carry the look() result back as a function_response with the same id
    second = client.models.seen[1]
    fr = second[-1].parts[0].function_response
    assert fr.name == "look" and fr.id == "c1" and fr.response["scene"]["cup"]["present"] is True
    # the model's own turn is appended unchanged (keeps thought signatures)
    assert second[1].role == "model"


def test_gemini_text_only_turn_is_nudged():
    script = [_resp(types.Part.from_text(text="Hmm.")),
              _resp(_fc("look", "c1")),
              _resp(_fc("finish", "c2", success=False, summary="nothing to do"))]
    _, tb = make()
    out = agent.run("x", GeminiPlanner(FakeClient(script)), tb, verbose=False)
    assert out.success is False and out.summary == "nothing to do"
