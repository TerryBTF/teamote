"""Render the TeaMote demo video pieces that need no new footage, plus a timed rough cut.

    uv run --no-project --with playwright python video/render.py          # everything
    uv run --no-project --with playwright python video/render.py 1 12 13  # only some shots

Output (git-ignored): data/video/build/shotNN.mp4 and data/video/build/rough_cut.mp4.
Shots marked "todo" become placeholder cards (what to shoot + the planned subtitle), so the rough cut
already has the final timing; swap them for real footage in the editor (or drop the file into SHOTS).
Edit text in video/cards.html (title / next / end cards) or in SHOTS below (subtitles, durations).
"""
import glob, os, subprocess, sys, tempfile
from pathlib import Path
from urllib.parse import urlencode

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
CARDS = (ROOT / "video/cards.html").as_uri()
SRC = ROOT / "data/video"
OUT = ROOT / "data/video/build"
FPS, W, H = 30, 1920, 1080

# (shot, kind, duration_s, options) — mirrors docs/08-demo-video.md
SHOTS = [
    (1, "card", 6, {"card": "title"}),
    (2, "todo", 8, {"what": "Someone away from the table raises two fingers at the laptop",
                    "src": "Phone", "text": "For anyone who can’t easily get up."}),
    (3, "todo", 16, {"what": "App: ☝️ start order → ✌️ green tea → ✊ no sugar; the robot speaks each question",
                     "src": "OBS — app full screen", "text": "Order with a gesture…"}),
    (4, "todo", 6, {"what": "Same order by voice: “black tea, one sugar”",
                    "src": "OBS — app full screen", "text": "…or just say it."}),
    (5, "todo", 8, {"what": "The agent runs look(), shows the table photo, asks to confirm; user shows 👍",
                    "src": "OBS — app full screen", "text": "It looks first, and nothing moves until you confirm."}),
    (6, "todo", 26, {"what": "MAIN SHOT — the arm takes a tea bag out of the box and drops it in the cup; app timeline as inset",
                     "src": "Phone (arm) + OBS (app)", "text": "A VLA policy we trained turns camera frames into actions."}),
    (7, "todo", 8, {"what": "look() verifies the result, the mug fills, receipt card",
                    "src": "OBS — app full screen", "text": "Then it checks its own work and reports back."}),
    (8, "todo", 8, {"what": "Cup removed or tipped → ⚡ change detected → the agent asks a human",
                    "src": "Phone + OBS (or sim: press D → no_cup / cup_tipped)", "text": "When the world changes, it notices."}),
    (9, "todo", 6, {"what": "Open palm ✋ while the arm is moving → it stops",
                    "src": "Phone", "text": "An open palm stops it."}),
    (10, "clip", 12, {"file": "teleop_teabag.mp4", "crop_y": 300, "tag": "02  Training",
                      "text": "We taught it by demonstration, move for move."}),
    (11, "clip", 6, {"file": "station_ui.mp4", "crop_y": 260, "tag": "02  Training",
                     "text": "Joints and two cameras recorded → dataset → VLA."}),
    (12, "card", 6, {"card": "next"}),
    (13, "card", 6, {"card": "end"}),
]


def chrome_path():
    """Use any Chromium Playwright already downloaded, so a version mismatch never forces a download."""
    if os.environ.get("CHROME"):
        return os.environ["CHROME"]
    found = sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux*/chrome")))
    return found[-1] if found else None


def open_card(page, **params):
    page.goto(f"{CARDS}?{urlencode(params)}")
    page.wait_for_load_state("networkidle")
    page.evaluate("document.fonts.ready")


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


ENC = ["-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-r", str(FPS),
       "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart"]
SILENCE = ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]


def render_card(page, out, dur, card):
    """Animated card: seek the CSS animations frame by frame and pipe screenshots to ffmpeg."""
    open_card(page, card=card)
    n = int(dur * FPS)
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-framerate", str(FPS),
                             "-i", "-", *SILENCE, "-t", str(dur),
                             "-vf", f"fade=in:st=0:d=0.4,fade=out:st={dur - 0.5}:d=0.5", *ENC, str(out)],
                            stdin=subprocess.PIPE)
    for i in range(n):
        page.evaluate(f"window.seek({i / FPS})")
        proc.stdin.write(page.screenshot(type="png"))
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed for {out}")


def render_todo(page, out, dur, shot, o, tmp):
    png = Path(tmp) / f"todo{shot}.png"
    open_card(page, card="placeholder", shot=f"SHOT {shot:02d} · TO SHOOT · {dur}s",
              what=o["what"], src=f"Footage: {o['src']}", text=o.get("text", ""))
    page.screenshot(path=str(png))
    ffmpeg("-loop", "1", "-framerate", str(FPS), "-i", str(png), *SILENCE, "-t", str(dur),
           "-vf", "format=yuv420p", *ENC, str(out))


def render_clip(page, out, dur, o, tmp):
    """Real footage: crop to 16:9, stretch to the planned duration, burn in subtitle + corner tag."""
    src = SRC / o["file"]
    if not src.exists():
        raise FileNotFoundError(f"{src} missing — put the converted clip in data/video/")
    png = Path(tmp) / f"sub_{o['file']}.png"
    page.set_viewport_size({"width": W, "height": H})
    open_card(page, card="sub", bg="transparent", text=o.get("text", ""), tag=o.get("tag", ""))
    page.screenshot(path=str(png), omit_background=True)
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                            str(src)], capture_output=True, text=True, check=True)
    speed = dur / float(probe.stdout.strip())
    vf = (f"[0:v]scale={W}:-2,crop={W}:{H}:0:{o.get('crop_y', 0)},setpts={speed:.4f}*PTS,fps={FPS},"
          f"fade=in:st=0:d=0.3,fade=out:st={dur - 0.4}:d=0.4[v];"
          f"[1:v]format=rgba,fade=in:st=0.4:d=0.4:alpha=1,fade=out:st={dur - 0.8}:d=0.4:alpha=1[s];"
          f"[v][s]overlay=0:0:shortest=1,format=yuv420p[out]")
    ffmpeg("-i", str(src), "-loop", "1", "-framerate", str(FPS), "-i", str(png), *SILENCE,
           "-filter_complex", vf, "-map", "[out]", "-map", "2:a", "-t", str(dur), *ENC, str(out))


def main():
    only = {int(a) for a in sys.argv[1:]}
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p, tempfile.TemporaryDirectory() as tmp:
        browser = p.chromium.launch(executable_path=chrome_path())
        page = browser.new_page(viewport={"width": W, "height": H})
        for shot, kind, dur, o in SHOTS:
            if only and shot not in only:
                continue
            out = OUT / f"shot{shot:02d}.mp4"
            print(f"shot {shot:2d}  {kind:4s}  {dur:2d}s  -> {out.relative_to(ROOT)}", flush=True)
            if kind == "card":
                render_card(page, out, dur, o["card"])
            elif kind == "todo":
                render_todo(page, out, dur, shot, o, tmp)
            else:
                render_clip(page, out, dur, o, tmp)
        browser.close()

    parts = [OUT / f"shot{s:02d}.mp4" for s, *_ in SHOTS]
    if all(f.exists() for f in parts):
        lst = OUT / "concat.txt"
        lst.write_text("".join(f"file '{f.name}'\n" for f in parts))
        ffmpeg("-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart",
               str(OUT / "rough_cut.mp4"))
        total = sum(d for _, _, d, _ in SHOTS)
        print(f"rough cut -> {(OUT / 'rough_cut.mp4').relative_to(ROOT)}  ({total // 60}:{total % 60:02d})")


if __name__ == "__main__":
    main()
