"""CLI.

  # offline: simulated kitchen + rule planner (no API keys, no arm)
  uv run python -m kitchen_agent --planner rule --scenario cup_has_tea --gesture two --yes

  # Gemini agent on the simulated kitchen (needs GEMINI_API_KEY or Vertex env vars)
  uv run python -m kitchen_agent --scenario no_black_tea --task "black tea please"

  # real arm + real table camera (stop Station's usb-video first so OpenCV can open the camera)
  uv run python -m kitchen_agent --robot station --camera /dev/video4 --gesture one
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys

from dotenv import load_dotenv

from . import agent
from .config import GESTURE_TASKS
from .tools import ToolBox
from .voice import AutoConfirmer, KeyboardConfirmer, Speaker
from .world import SCENARIOS, make_world


def gemini_client():
    from google import genai
    # GEMINI_API_KEY -> Gemini Developer API; or GOOGLE_GENAI_USE_VERTEXAI=true + GOOGLE_CLOUD_PROJECT
    # + GOOGLE_CLOUD_LOCATION (e.g. global) for the event's Google Cloud project.
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            or os.environ.get("GOOGLE_GENAI_USE_VERTEXAI")):
        sys.exit("No Gemini credentials: set GEMINI_API_KEY, or GOOGLE_GENAI_USE_VERTEXAI=true + "
                 "GOOGLE_CLOUD_PROJECT + GOOGLE_CLOUD_LOCATION (see .env.example). Or use --planner rule.")
    return genai.Client()


def main(argv=None):
    load_dotenv()
    p = argparse.ArgumentParser(prog="kitchen_agent", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--task", help="free-text request")
    src.add_argument("--gesture", choices=sorted(GESTURE_TASKS), help="gesture name -> configured request")
    p.add_argument("--planner", choices=["gemini", "rule"], default="gemini")
    p.add_argument("--robot", choices=["sim", "station"], default="sim")
    p.add_argument("--scenario", choices=sorted(SCENARIOS), default="normal", help="sim only")
    p.add_argument("--camera", help="OpenCV device/path for the table camera (default: sim world / none)")
    p.add_argument("--image", help="use a still photo as the camera (to test the vision prompt)")
    p.add_argument("--yes", action="store_true", help="auto-confirm (tests); default asks on the keyboard")
    p.add_argument("--no-tts", action="store_true", help="print speech only, don't call ElevenLabs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(name)s: %(message)s")

    request = a.task or GESTURE_TASKS[a.gesture]
    client = None
    if a.planner == "gemini" or a.camera or a.image:
        client = gemini_client()

    # robot
    world = None
    if a.robot == "sim":
        from .robot import SimRobot
        world = make_world(a.scenario, a.seed)
        robot = SimRobot(world)
        print(f"sim scenario '{a.scenario}': {SCENARIOS[a.scenario]}")
    else:
        from .robot import StationRobot
        robot = StationRobot()

    run_dir = agent.new_run_dir(a.gesture or "task")

    # perception
    if a.camera or a.image:
        from .perception import Camera, GeminiPerception, ImageFile
        cam = Camera(a.camera) if a.camera else ImageFile(a.image)
        perception = GeminiPerception(cam, client, save_dir=run_dir)
    elif world is not None:
        from .perception import SimPerception
        perception = SimPerception(world)
    else:
        sys.exit("--robot station needs --camera (the agent must be able to look)")

    from .planner import GeminiPlanner, RulePlanner
    planner = GeminiPlanner(client) if a.planner == "gemini" else RulePlanner()
    toolbox = ToolBox(robot=robot, perception=perception, speaker=Speaker(tts=not a.no_tts),
                      confirmer=AutoConfirmer(True) if a.yes else KeyboardConfirmer())

    # Ctrl+C = ✋ STOP: block further motion, let the loop end cleanly.
    def on_sigint(*_):
        if toolbox.stop_event.is_set():
            raise KeyboardInterrupt
        print("\n  ✋ STOP requested (Ctrl+C again to abort)")
        toolbox.stop_event.set()
    signal.signal(signal.SIGINT, on_sigint)

    try:
        out = agent.run(request, planner, toolbox, run_dir=run_dir)
    finally:
        if hasattr(robot, "close"):
            robot.close()
    if world is not None:
        print(f"final sim world: mug={world.cup_contents} supplies={world.supplies} table={world.on_table}")
    return 0 if out.success else 1


if __name__ == "__main__":
    sys.exit(main())
