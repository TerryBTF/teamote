"""The agent loop: planner proposes tool calls -> toolbox executes them (with guardrails) -> results go back.

Every step is written to logs/runs/<timestamp>/trace.jsonl (plus camera frames), which is our
evidence for "what we tested and improved" and lets us replay what the AI decided during the demo.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

from .config import MAX_STEPS
from .tools import ToolBox, ToolCall

log = logging.getLogger("kitchen_agent")
REPO = Path(__file__).resolve().parents[2]


@dataclass
class Outcome:
    success: bool | None
    summary: str
    steps: int
    tool_calls: int
    seconds: float
    run_dir: Path | None


class Trace:
    def __init__(self, run_dir: Path | None, on_event=None):
        self.run_dir = run_dir
        self.on_event = on_event
        self.f = None
        if run_dir:
            run_dir.mkdir(parents=True, exist_ok=True)
            self.f = (run_dir / "trace.jsonl").open("a")

    def write(self, **rec):
        rec["t"] = round(time.time(), 3)
        if self.on_event:
            try:
                self.on_event(rec)
            except Exception:  # a UI problem must never stop the robot loop
                log.exception("on_event failed")
        if self.f:
            self.f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            self.f.flush()

    def close(self):
        if self.f:
            self.f.close()


def new_run_dir(tag: str = "") -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = REPO / "logs" / "runs" / (f"{stamp}-{tag}" if tag else stamp)
    d, i = base, 1
    while d.exists():
        i += 1
        d = base.with_name(f"{base.name}-{i}")
    return d


def _short(d: dict, n: int = 160) -> str:
    s = json.dumps(d, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[: n - 1] + "…"


def run(request: str, planner, toolbox: ToolBox, run_dir: Path | None = None,
        max_steps: int = MAX_STEPS, verbose: bool = True, on_event=None) -> Outcome:
    trace = Trace(run_dir, on_event)
    t0 = time.time()
    n_calls = 0
    trace.write(event="request", request=request)
    if verbose:
        print(f"\n=== request: {request}")
    turn = planner.start(request)
    step = 0
    try:
        for step in range(1, max_steps + 1):
            if turn.text:
                trace.write(event="model_text", step=step, text=turn.text)
                if verbose:
                    print(f"  💭 {turn.text.strip()[:300]}")
            if not turn.calls:
                trace.write(event="no_tool_call", step=step)
                turn = planner.step([])
                continue
            results: list[tuple[ToolCall, dict]] = []
            for call in turn.calls:
                res = toolbox.call(call)
                n_calls += 1
                results.append((call, res))
                trace.write(event="tool", step=step, name=call.name, args=call.args, result=res)
                if verbose:
                    mark = "✅" if res.get("ok") else "❌"
                    print(f"  [{step:02d}] {mark} {call.name}({_short(call.args, 80)}) -> {_short(res)}")
                if toolbox.done or res.get("stopped"):
                    break
            if toolbox.done or any(r.get("stopped") for _, r in results):
                break
            turn = planner.step(results)
        else:
            trace.write(event="max_steps")
            if verbose:
                print(f"  ⚠️  hit max_steps={max_steps}")
    finally:
        out = Outcome(toolbox.success, toolbox.summary or ("stopped" if toolbox.stop_event.is_set() else ""),
                      step, n_calls, round(time.time() - t0, 1), run_dir)
        trace.write(event="outcome", success=out.success, summary=out.summary, steps=out.steps,
                    tool_calls=out.tool_calls, seconds=out.seconds)
        trace.close()
    if verbose:
        print(f"=== outcome: success={out.success} · {out.summary} · {out.tool_calls} calls · {out.seconds}s"
              + (f" · trace {run_dir}" if run_dir else ""))
    return out
