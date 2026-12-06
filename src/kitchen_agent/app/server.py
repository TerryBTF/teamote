"""App server. Serves the remote user's page and runs the agent.

  uv run --extra voice --extra claude python -m kitchen_agent.app   # Claude Code agent (default), http://localhost:8000
  uv run python -m kitchen_agent.app --planner rule         # sim kitchen + rule planner (no keys, no login)
  uv run python -m kitchen_agent.app --planner gemini       # Gemini agent
  uv run python -m kitchen_agent.app --robot station --camera /dev/video4 --planner gemini
  uv run python -m kitchen_agent.app --https --host 0.0.0.0 # open from a 2nd laptop: https://<this-ip>:8000

A second laptop needs HTTPS (or localhost via an SSH tunnel), because browsers only give
webcam/microphone access to secure pages.
"""

from __future__ import annotations

import argparse
import re
import asyncio
import itertools
import logging
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import agent
from ..config import GESTURE_TASKS, ITEMS
from ..tools import ToolBox
from ..world import SCENARIOS, make_world
from .dialog import OrderDialog
from .speech import ElevenSpeech

log = logging.getLogger("kitchen_agent.app")
STATIC = Path(__file__).parent / "static"


# ---------------------------------------------------------------------------- event bus
class Bus:
    """Append-only event list; the page long-polls /api/events?after=N."""

    def __init__(self):
        self.events: list[dict] = []
        self.cv = threading.Condition()
        self.seq = itertools.count(1)

    def push(self, **ev) -> dict:
        with self.cv:
            ev["seq"] = next(self.seq)
            ev.setdefault("t", round(time.time(), 3))
            self.events.append(ev)
            del self.events[:-500]
            self.cv.notify_all()
        return ev

    def since(self, after: int, timeout: float) -> list[dict]:
        with self.cv:
            self.cv.wait_for(lambda: self.events and self.events[-1]["seq"] > after, timeout=timeout)
            return [e for e in self.events if e["seq"] > after]


# ---------------------------------------------------------------------------- agent <-> page bridges
class WebSpeaker:
    def __init__(self, bus: Bus, speech: ElevenSpeech, audio: dict):
        self.bus, self.speech, self.audio = bus, speech, audio

    def say(self, text: str) -> dict:
        mp3 = self.speech.tts(text)
        url = None
        if mp3:
            aid = uuid.uuid4().hex[:12]
            self.audio[aid] = mp3
            url = f"/api/audio/{aid}"
        self.bus.push(type="say", text=text, audio=url)
        return {"ok": True, "spoken": bool(mp3)}


class WebConfirmer:
    """ask_confirm(): show the question on the page, wait for 👍/👎 (gesture, voice or button)."""

    def __init__(self, bus: Bus, stop_event: threading.Event, timeout: float = 120.0):
        self.bus, self.stop_event, self.timeout = bus, stop_event, timeout
        self.pending: dict | None = None
        self.lock = threading.Lock()

    def confirm(self, question: str) -> bool:
        ev = threading.Event()
        cid = uuid.uuid4().hex[:8]
        with self.lock:
            self.pending = {"id": cid, "event": ev, "answer": None}
        self.bus.push(type="confirm", id=cid, question=question)
        deadline = time.time() + self.timeout
        while not ev.wait(0.2):
            if self.stop_event.is_set() or time.time() > deadline:
                break
        with self.lock:
            answer = bool(self.pending and self.pending["answer"])
            reason = "answered" if ev.is_set() else ("stopped" if self.stop_event.is_set() else "timeout")
            self.pending = None
        self.bus.push(type="confirm_done", id=cid, answer=answer, reason=reason)
        return answer

    def answer(self, cid: str | None, yes: bool) -> bool:
        with self.lock:
            if not self.pending or (cid and cid != self.pending["id"]):
                return False
            self.pending["answer"] = yes
            self.pending["event"].set()
            return True


# ---------------------------------------------------------------------------- app state
class App:
    def __init__(self, args):
        self.args = args
        self.bus = Bus()
        self.speech = ElevenSpeech()
        self.audio: dict[str, bytes] = {}
        self.scenario = args.scenario
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.toolbox: ToolBox | None = None
        self.confirmer: WebConfirmer | None = None
        self.world = None
        self.robot = None          # station robot is kept connected between requests
        self.client = None
        self.dialog = OrderDialog(say=self.say_async, push=self.bus.push, start_run=self.start)
        self.claude = None
        if args.planner == "claude":            # the team's Claude Code agent from ./voice-agent
            from .claude_backend import ClaudeBackend
            self.claude_stop = threading.Event()
            self.confirmer = WebConfirmer(self.bus, self.claude_stop)
            speaker = WebSpeaker(self.bus, self.speech, self.audio)

            def confirm(question: str) -> bool:
                speaker.say(question)
                return self.confirmer.confirm(question)

            self.claude = ClaudeBackend(push=self.bus.push, speak=speaker.say, confirm=confirm,
                                        log_root=agent.REPO / "logs" / "claude",
                                        camera_source=args.claude_camera, camera_index=args.claude_camera_index)
        elif args.planner == "gemini" or args.camera:
            from ..__main__ import gemini_client
            self.client = gemini_client()

    def say_async(self, text: str):
        threading.Thread(target=WebSpeaker(self.bus, self.speech, self.audio).say, args=(text,), daemon=True).start()

    @property
    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, text: str, source: str) -> str:
        if self.claude is not None:
            return self._start_claude(text, source)
        with self.lock:
            if self.busy:
                raise HTTPException(409, "robot is busy; say stop or wait")
            run_dir = agent.new_run_dir(source)
            stop = threading.Event()
            self.confirmer = WebConfirmer(self.bus, stop)
            robot, perception = self._robot_and_eyes(run_dir)
            from ..planner import GeminiPlanner, RulePlanner
            planner = GeminiPlanner(self.client) if self.args.planner == "gemini" else RulePlanner()
            self.toolbox = ToolBox(robot=robot, perception=perception,
                                   speaker=WebSpeaker(self.bus, self.speech, self.audio),
                                   confirmer=self.confirmer, stop_event=stop)
            run_id = run_dir.name
            self.bus.push(type="user", source=source, text=text, run=run_id)

            def on_event(rec):
                if rec.get("event") == "tool" and rec.get("name") == "look":
                    scene = (rec.get("result") or {}).get("scene") or {}
                    if scene.get("_image"):
                        rec = {**rec, "image": f"/api/runs/{run_id}/{scene['_image']}"}
                self.bus.push(type="agent", run=run_id, **{k: v for k, v in rec.items() if k != "t"})

            def work():
                try:
                    agent.run(text, planner, self.toolbox, run_dir=run_dir, verbose=True, on_event=on_event)
                except Exception as e:
                    log.exception("agent crashed")
                    self.bus.push(type="error", text=f"{type(e).__name__}: {e}")
                finally:
                    if self.world is not None:
                        self.bus.push(type="world", mug=self.world.cup_contents, supplies=self.world.supplies,
                                      table=self.world.on_table)
                    self.bus.push(type="idle")

            self.thread = threading.Thread(target=work, daemon=True)
            self.thread.start()
            return run_id

    def _start_claude(self, text: str, source: str) -> str:
        with self.lock:
            if self.busy:
                raise HTTPException(409, "robot is busy; say stop or wait")
            run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{source}"
            self.claude_stop.clear()
            self.bus.push(type="user", source=source, text=text, run=run_id)

            def work():
                try:
                    self.claude.ask(text, run_id)
                except Exception as e:
                    log.exception("claude agent crashed")
                    self.bus.push(type="error", text=f"{type(e).__name__}: {e}")
                finally:
                    self.bus.push(type="idle")

            self.thread = threading.Thread(target=work, daemon=True)
            self.thread.start()
            return run_id

    def _robot_and_eyes(self, run_dir: Path):
        a = self.args
        if a.robot == "sim":
            from ..robot import SimRobot
            self.world = make_world(self.scenario, int(time.time()))
            robot = SimRobot(self.world, step_delay=a.sim_delay)
        else:
            from ..robot import StationRobot
            if self.robot is None:
                self.robot = StationRobot()
            robot = self.robot
        if a.camera:
            from ..perception import GeminiPerception
            return robot, GeminiPerception(self.camera(), self.client, save_dir=run_dir)
        if self.world is None:
            raise HTTPException(400, "--robot station needs --camera")
        from ..perception import SimPerception
        return robot, SimPerception(self.world)

    def camera(self):
        """The table camera, opened once and shared by look() and the live view."""
        if not hasattr(self, "_cam"):
            from ..perception import Camera
            self._cam = Camera(self.args.camera)
        return self._cam

    def stop(self):
        was_busy = self.busy
        if self.toolbox:
            self.toolbox.stop_event.set()
        if self.claude is not None:
            self.claude_stop.set()      # aborts a pending ask_confirm
            self.claude.stop()          # stops the VLA policy loop and interrupts Claude
        self.bus.push(type="stop")
        if self.dialog.cancel(reason="stopped", source=None):
            return
        if was_busy:
            self.say_async("Stopped. I won't move until you ask again.")


# ---------------------------------------------------------------------------- HTTP API
class RequestIn(BaseModel):
    text: str | None = None
    gesture: str | None = None
    source: str = "text"


class ConfirmIn(BaseModel):
    id: str | None = None
    answer: bool
    source: str = "button"


class OrderIn(BaseModel):
    action: str                 # begin | choose | gesture | say | cancel
    value: str | int | None = None
    gesture: str | None = None
    text: str | None = None
    source: str = "gesture"


class ScenarioIn(BaseModel):
    scenario: str


def build(args) -> FastAPI:
    st = App(args)
    api = FastAPI(title="Kitchen Helper")

    @api.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @api.get("/manifest.webmanifest")
    def manifest():
        return FileResponse(STATIC / "manifest.webmanifest", media_type="application/manifest+json")

    @api.get("/apple-touch-icon.png")
    def touch_icon():
        return FileResponse(STATIC / "icons" / "apple-touch-icon.png")

    @api.get("/teamote.crt")
    def cert():
        """The self-signed HTTPS certificate, so an iPhone can install and trust it (see docs/07)."""
        if not args.https:
            raise HTTPException(404, "server is not running with --https")
        return FileResponse(cert_paths()[1], media_type="application/x-x509-ca-cert", filename="teamote.crt")

    api.mount("/static", StaticFiles(directory=STATIC), name="static")

    @api.get("/api/config")
    def config():
        return {"gestures": GESTURE_TASKS, "items": ITEMS, "robot": args.robot, "planner": args.planner,
                "camera": bool(args.camera), "scenario": st.scenario, "scenarios": SCENARIOS,
                "tts": st.speech.available, "stt": st.speech.available, "busy": st.busy,
                "order": st.dialog.snapshot(),
                "last_seq": st.bus.events[-1]["seq"] if st.bus.events else 0}

    @api.get("/api/events")
    async def events(after: int = 0):
        evs = await asyncio.to_thread(st.bus.since, after, 15.0)
        return {"events": evs}

    @api.post("/api/request")
    def request(r: RequestIn):
        text = r.text or GESTURE_TASKS.get(r.gesture or "")
        if not text:
            raise HTTPException(400, "need text or a known gesture")
        return {"run": st.start(text.strip(), r.source)}

    @api.post("/api/order")
    def order(o: OrderIn):
        d = st.dialog
        if o.action != "cancel" and st.busy:
            raise HTTPException(409, "robot is busy; say stop or wait")
        if o.action == "begin":
            ok = d.begin(o.source)
        elif o.action == "choose":
            ok = d.choose(o.value, o.source)
        elif o.action == "gesture":
            ok = d.choose_gesture(o.gesture or "", o.source)
        elif o.action == "say":
            ok = d.utterance(o.text or "", o.source)
        elif o.action == "cancel":
            ok = d.cancel(source=o.source)
        else:
            raise HTTPException(400, "unknown action")
        return {"ok": ok, "order": d.snapshot()}

    @api.post("/api/confirm")
    def confirm(c: ConfirmIn):
        ok = bool(st.confirmer and st.confirmer.answer(c.id, c.answer))
        if ok:
            st.bus.push(type="user", source=c.source, text="👍 yes" if c.answer else "👎 no")
        return {"ok": ok}

    @api.post("/api/stop")
    def stop():
        st.stop()
        return {"ok": True}

    @api.post("/api/scenario")
    def scenario(s: ScenarioIn):
        if s.scenario not in SCENARIOS:
            raise HTTPException(400, "unknown scenario")
        st.scenario = s.scenario
        st.bus.push(type="info", text=f"sim scenario: {s.scenario} — {SCENARIOS[s.scenario]}")
        return {"ok": True}

    @api.post("/api/stt")
    async def stt(audio: UploadFile = File(...)):
        data = await audio.read()
        if len(data) < 1000:
            raise HTTPException(400, "recording too short")
        try:
            text = await asyncio.to_thread(st.speech.stt, data, audio.filename or "speech.webm")
        except RuntimeError as e:
            raise HTTPException(503, str(e))
        except Exception as e:
            raise HTTPException(502, f"speech-to-text failed: {e}")
        return {"text": text}

    @api.get("/api/kitchen.jpg")
    def kitchen():
        """Live table-camera frame for the page's "remote kitchen" view (polled a few times a second)."""
        if not args.camera:
            raise HTTPException(404, "no table camera (sim mode)")
        try:
            jpg = st.camera().jpeg(quality=70, flush=0)
        except Exception as e:
            raise HTTPException(503, str(e))
        return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @api.get("/api/audio/{aid}")
    def audio(aid: str):
        mp3 = st.audio.get(aid)
        if mp3 is None:
            raise HTTPException(404)
        return Response(mp3, media_type="audio/mpeg")

    @api.get("/api/claude/{rel:path}")
    def claude_file(rel: str):
        p = st.claude.file(rel) if st.claude else None
        if p is None:
            raise HTTPException(404)
        return FileResponse(p)

    @api.get("/api/runs/{run}/{name}")
    def run_file(run: str, name: str):
        p = (agent.REPO / "logs" / "runs" / run / name).resolve()
        if not str(p).startswith(str((agent.REPO / "logs" / "runs").resolve())) or not p.is_file():
            raise HTTPException(404)
        return FileResponse(p)

    @api.exception_handler(HTTPException)
    async def http_err(_, e: HTTPException):
        return JSONResponse({"error": e.detail}, status_code=e.status_code)

    return api


def local_names() -> list[str]:
    """Names/addresses a phone may use to reach this machine: localhost, LAN + Tailscale IPs, Tailscale DNS name."""
    import json
    import socket
    names = {"localhost", "127.0.0.1", socket.gethostname()}
    try:
        names.update(subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=3).stdout.split())
    except Exception:
        pass
    try:  # macOS has no `hostname -I`: read the IPv4 addresses from ifconfig (Wi-Fi, Ethernet, USB hotspot)
        out = subprocess.run(["ifconfig"], capture_output=True, text=True, timeout=3).stdout
        names.update(ip for ip in re.findall(r"\binet (\d+\.\d+\.\d+\.\d+)", out) if not ip.startswith("127."))
    except Exception:
        pass
    if shutil.which("tailscale"):
        try:
            st = json.loads(subprocess.run(["tailscale", "status", "--json"], capture_output=True, text=True, timeout=3).stdout)
            names.update(st["Self"].get("TailscaleIPs", []))
            if st["Self"].get("DNSName"):
                names.add(st["Self"]["DNSName"].rstrip("."))
        except Exception:
            pass
    return sorted(n for n in names if ":" not in n)          # skip IPv6


def cert_paths() -> tuple[str, str]:
    """Self-signed cert that iOS accepts once trusted: CA + serverAuth + SANs, < 825 days.
    SANs: this machine's current names plus every iPhone Personal Hotspot address (172.20.10.1-14, USB or Wi-Fi),
    so the phone trusts it once. Regenerated only when the machine gets an address the cert doesn't cover."""
    d = Path.home() / ".cache" / "kitchen_agent"
    d.mkdir(parents=True, exist_ok=True)
    key, crt, sans_file = d / "key.pem", d / "cert.pem", d / "sans.txt"
    hotspot = [f"172.20.10.{i}" for i in range(1, 15)]
    names = sorted(set(local_names()) | set(hotspot))
    entry = lambda n: ("IP:" if n.replace(".", "").isdigit() else "DNS:") + n  # noqa: E731
    covered = set(sans_file.read_text().split(",")) if sans_file.exists() else set()
    if not crt.exists() or not {entry(n) for n in local_names()} <= covered:
        sans = ",".join(entry(n) for n in names)
        if not shutil.which("openssl"):
            raise SystemExit("--https needs openssl")
        # Own minimal config instead of -addext: OpenSSL 1.1 (e.g. miniconda's) adds the default v3_ca
        # basicConstraints on top of -addext, and the duplicate extension makes Python reject the cert.
        cnf = d / "openssl.cnf"
        cnf.write_text("[req]\ndistinguished_name = dn\nx509_extensions = v3\nprompt = no\n"
                       "[dn]\nCN = TeaMote local\n"
                       "[v3]\nsubjectAltName = " + sans + "\n"
                       "basicConstraints = critical,CA:TRUE\n"
                       "keyUsage = critical,digitalSignature,keyEncipherment,keyCertSign\n"
                       "extendedKeyUsage = serverAuth\n"
                       "subjectKeyIdentifier = hash\n")
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-sha256", "-nodes", "-days", "365",
                        "-config", str(cnf), "-extensions", "v3", "-keyout", str(key), "-out", str(crt)],
                       check=True, capture_output=True)
        import ssl
        try:  # fail here with a clear message rather than deep inside uvicorn
            ssl.create_default_context(ssl.Purpose.CLIENT_AUTH).load_cert_chain(str(crt), str(key))
        except ssl.SSLError as e:
            crt.unlink(missing_ok=True)
            raise SystemExit(f"generated certificate is not accepted by Python's SSL ({e}); "
                             f"openssl used: {shutil.which('openssl')}")
        sans_file.write_text(sans)
    return str(key), str(crt)


def main(argv=None):
    load_dotenv()
    load_dotenv(agent.REPO / "voice-agent" / ".env")     # CAMERA_SOURCE, VLA_POLICY, CLAUDE_MODEL ... for --planner claude
    p = argparse.ArgumentParser(prog="kitchen_agent.app", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--planner", choices=["claude", "gemini", "rule"], default="claude",
                   help="claude (default) = the team's Claude Code agent (voice-agent: camera + VLA; "
                        "needs uv sync --extra claude); rule/gemini = built-in sim agents")
    p.add_argument("--claude-camera", choices=["station", "dataset", "webcam"], default=None,
                   help="camera for the Claude agent: station = robot cameras via NormaCore Station "
                        "(default: $CAMERA_SOURCE or dataset frames from the HF Hub)")
    p.add_argument("--claude-camera-index", type=int, default=None, help="webcam index for --claude-camera webcam")
    p.add_argument("--robot", choices=["sim", "station"], default="sim")
    p.add_argument("--scenario", choices=sorted(SCENARIOS), default="normal")
    p.add_argument("--sim-delay", type=float, default=0.8, help="seconds per simulated arm motion")
    p.add_argument("--camera", help="table camera for the agent (OpenCV device/path)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--https", action="store_true", help="self-signed HTTPS so a 2nd laptop gets webcam/mic access")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    import uvicorn
    ssl = dict(zip(("ssl_keyfile", "ssl_certfile"), cert_paths())) if a.https else {}
    scheme = "https" if a.https else "http"
    print(f"\n  TeaMote → {scheme}://localhost:{a.port}   (robot={a.robot}, planner={a.planner})")
    if a.host == "0.0.0.0":
        for n in local_names():
            if n not in ("localhost", "127.0.0.1"):
                print(f"            {scheme}://{n}:{a.port}")
        if a.https:
            print(f"  iPhone: install the certificate once from {scheme}://<address>:{a.port}/teamote.crt (see docs/07)")
    print()
    uvicorn.run(build(a), host=a.host, port=a.port, log_level="warning", **ssl)
