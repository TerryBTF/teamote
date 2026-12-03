"""Order dialog: ☝️ order → tea → sugar → request handed to the agent; cancel, timeout, voice answers."""

import time

import pytest

from kitchen_agent.app.dialog import OrderDialog, order_text, parse_choice
from kitchen_agent.planner import parse_request


class Rig:
    def __init__(self, timeout=30.0):
        self.said, self.events, self.runs = [], [], []
        self.d = OrderDialog(say=self.said.append, push=lambda **e: self.events.append(e) or e,
                             start_run=lambda text, src: self.runs.append(text) or "run", timeout=timeout)


def test_gesture_flow_black_one_sugar():
    r = Rig()
    assert r.d.choose_gesture("Pointing_Up")          # ☝️ order
    assert r.d.step == "tea" and "Which tea" in r.said[-1]
    assert r.d.choose_gesture("Pointing_Up")          # ☝️ black tea
    assert r.d.step == "sugar"
    assert r.d.choose_gesture("Pointing_Up")          # ☝️ one sugar
    assert r.d.step == "idle"
    assert r.runs == ["Make me black tea with one sugar cube."]


def test_gesture_flow_green_no_sugar():
    r = Rig()
    r.d.choose_gesture("Pointing_Up")
    r.d.choose_gesture("Victory")
    r.d.choose_gesture("Closed_Fist")
    assert r.runs == ["Make me green tea, no sugar."]


def test_wrong_gestures_are_ignored():
    r = Rig()
    assert not r.d.choose_gesture("Victory")          # ✌️ does not start an order
    r.d.begin()
    assert not r.d.choose_gesture("Closed_Fist")      # ✊ is not a tea option
    assert r.d.step == "tea"


@pytest.mark.parametrize("tea,sugar", [("black_tea", 0), ("black_tea", 2), ("green_tea", 1)])
def test_order_text_round_trips_through_planner(tea, sugar):
    want = parse_request(order_text(tea, sugar))
    assert want[tea] == 1 and want["sugar"] == sugar


def test_cancel():
    r = Rig()
    r.d.begin()
    assert r.d.cancel()
    assert r.d.step == "idle" and not r.runs
    assert r.events[-1]["type"] == "order" and r.events[-1]["reason"] == "cancelled"
    assert not r.d.cancel()                            # nothing to cancel


def test_timeout_cancels():
    r = Rig(timeout=0.05)
    r.d.begin()
    time.sleep(0.2)
    assert r.d.step == "idle" and "cancelled" in r.said[-1]


@pytest.mark.parametrize("step,text,value", [
    ("tea", "green please", "green_tea"), ("tea", "the black one", "black_tea"), ("tea", "two", "green_tea"),
    ("sugar", "no sugar", 0), ("sugar", "none", 0), ("sugar", "two cubes", 2), ("sugar", "just one", 1),
    ("tea", "hmm", None), ("sugar", "maybe", None)])
def test_parse_choice(step, text, value):
    assert parse_choice(step, text) == value


def test_voice_flow():
    r = Rig()
    r.d.begin("voice")
    assert r.d.utterance("green tea")
    assert not r.d.utterance("banana")                 # re-asks, stays on the step
    assert r.d.step == "sugar" and "didn't catch" in r.said[-1]
    assert r.d.utterance("two please")
    assert r.runs == ["Make me green tea with two sugar cubes."]
