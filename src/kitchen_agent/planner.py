"""Planners decide the next tool calls.

- GeminiPlanner: the real agent (Gemini function calling, one or more calls per turn).
- RulePlanner:   a hand-written baseline with the same tools. Useful offline, as a fallback if the
                 API is down at demo time, and as a comparison ("LLM vs rules") for the judges.

Interface: start(request) once, then step(results) -> Turn until the toolbox says done.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field

from .config import GEMINI_MODEL, ITEMS, SPEECH_LANGUAGE, TARGETS
from .tools import TOOL_SPECS, ToolCall


@dataclass
class Turn:
    calls: list[ToolCall] = field(default_factory=list)
    text: str | None = None          # model's free text (thinking out loud), logged only


SYSTEM_PROMPT = f"""You control a robot arm in the user's kitchen while the user is somewhere else (at work).
The user sends a request (from a hand gesture or voice). You make it happen safely and report back by voice.

Items (each at its own fixed supply spot): {json.dumps(ITEMS)}
Targets: {json.dumps(TARGETS)}

How to work:
1. look() first. Work out what the request needs given what is ALREADY in the mug
   (e.g. if a black tea bag is already in it, don't add another).
2. If something blocks the task (no mug, mug tipped over, an item ran out), do not move the arm.
   Explain with say(); if there is a reasonable alternative (e.g. green tea instead of black), offer it with ask_confirm.
3. Before the first arm motion, ask_confirm with the exact plan in one sentence. If the answer is no, stop.
4. Do one item at a time: pick -> place_into("cup") -> look() to verify the mug contents changed.
   If a pick or place fails, or look() shows it didn't work, say what happened and retry once.
   If it still fails, go_home, ask the human for help with say(), and finish(success=false).
5. When done: go_home, look() one last time, say() a one-sentence result, then finish().
Keep every spoken sentence short and natural, in {SPEECH_LANGUAGE}. Never claim success you didn't verify with look().
"""


class GeminiPlanner:
    def __init__(self, client, model: str = GEMINI_MODEL, system_prompt: str = SYSTEM_PROMPT):
        from google.genai import types

        self.types = types
        self.client = client
        self.model = model
        self.config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(name=s["name"], description=s["description"],
                                          parameters_json_schema=s["parameters"])
                for s in TOOL_SPECS])],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.2,
        )
        self.contents: list = []

    def start(self, request: str) -> Turn:
        t = self.types
        self.contents = [t.Content(role="user", parts=[t.Part.from_text(text=f"User request: {request}")])]
        return self._generate()

    def step(self, results: list[tuple[ToolCall, dict]]) -> Turn:
        t = self.types
        if results:
            parts = [t.Part(function_response=t.FunctionResponse(id=c.id, name=c.name, response=r))
                     for c, r in results]
        else:
            parts = [t.Part.from_text(text="Continue using the tools. Call finish() when the task is over.")]
        self.contents.append(t.Content(role="user", parts=parts))
        return self._generate()

    def _generate(self) -> Turn:
        resp = self.client.models.generate_content(model=self.model, contents=self.contents, config=self.config)
        cand = resp.candidates[0]
        # Append the model turn unchanged: newer Gemini models attach thought signatures that must be sent back.
        self.contents.append(cand.content)
        calls, texts = [], []
        for p in cand.content.parts or []:
            if p.function_call:
                calls.append(ToolCall(p.function_call.name, dict(p.function_call.args or {}), p.function_call.id))
            elif p.text and not getattr(p, "thought", False):
                texts.append(p.text)
        return Turn(calls, "\n".join(texts) or None)


# ---------------------------------------------------------------------------
# Rule-based baseline
# ---------------------------------------------------------------------------
_NUM = {"no": 0, "zero": 0, "one": 1, "a": 1, "an": 1, "two": 2, "three": 3, "1": 1, "2": 2, "3": 3}


def parse_request(text: str) -> Counter:
    """'black tea with two sugar cubes' -> Counter({'black_tea': 1, 'sugar': 2})"""
    s = text.lower()
    want: Counter = Counter()
    want["green_tea" if "green" in s else "black_tea"] = 1
    if not re.search(r"\bno sugar\b|without sugar", s):
        m = re.search(r"\b(\w+)\s+sugar", s)
        if m and m.group(1) in _NUM:
            want["sugar"] = _NUM[m.group(1)]
        elif "sugar" in s:
            want["sugar"] = 1
    return +want


def _cup_counts(scene: dict) -> Counter:
    return Counter(scene.get("cup", {}).get("contents", []))


class RulePlanner:
    def __init__(self):
        self.gen = None

    def start(self, request: str) -> Turn:
        self.gen = self._policy(request)
        return Turn(next(self.gen))

    def step(self, results) -> Turn:
        try:
            return Turn(self.gen.send([r for _, r in results]))
        except StopIteration:
            return Turn([])

    @staticmethod
    def _c(name, **args):
        return ToolCall(name, args)

    def _policy(self, request: str):
        c = self._c
        want = parse_request(request)
        (r,) = yield [c("look")]
        scene = r["scene"]
        cup = scene.get("cup", {})
        if not cup.get("present") or not cup.get("upright"):
            why = "I can't see your mug" if not cup.get("present") else "your mug is lying on its side"
            yield [c("say", text=f"Sorry, {why}, so I can't make the tea."),
                   c("finish", success=False, summary=why)]
            return
        need = want - _cup_counts(scene)
        tea = "green_tea" if want["green_tea"] else "black_tea"
        if need[tea] and scene["supplies"].get(tea, 0) <= 0:
            alt = "black_tea" if tea == "green_tea" else "green_tea"
            name = ITEMS[tea].split(' (')[0]
            (r,) = yield [c("ask_confirm", question=f"{name[0].upper() + name[1:]} has run out. "
                                                    f"Use {alt.replace('_', ' ')} instead?")]
            if r["answer"] != "yes":
                yield [c("say", text="Okay, I'll leave it."), c("finish", success=False, summary=f"{tea} ran out")]
                return
            n_tea = need.pop(tea)
            need = Counter({alt: n_tea, **need})        # tea first, then sugar
            self.confirmed = True
        if not need:
            yield [c("say", text="Your drink already has everything you asked for."),
                   c("finish", success=True, summary="nothing to add")]
            return
        plan = ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in need.items())
        if not getattr(self, "confirmed", False):
            (r,) = yield [c("ask_confirm", question=f"I'll put {plan} in your mug. Okay?")]
            if r["answer"] != "yes":
                yield [c("say", text="Cancelled."), c("finish", success=False, summary="user said no")]
                return
        for item in [k for k, n in need.items() for _ in range(n)]:
            for attempt in range(2):
                before = _cup_counts(scene)[item]
                rp, = yield [c("pick", item=item)]
                if rp.get("ok"):
                    yield [c("place_into", target="cup")]
                (r,) = yield [c("look")]
                scene = r["scene"]
                if _cup_counts(scene)[item] > before:
                    break
                yield [c("say", text=f"The {item.replace('_', ' ')} didn't make it into the mug, trying again.")]
            else:
                yield [c("go_home")]
                yield [c("look"), c("say", text="I couldn't do it after two tries. Could someone help?"),
                       c("finish", success=False, summary=f"failed to place {item}")]
                return
        yield [c("go_home")]
        yield [c("look"), c("say", text=f"Done: {plan} is in your mug."),
               c("finish", success=True, summary=f"added {plan}")]
