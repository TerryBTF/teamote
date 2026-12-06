"""Render the TeaMote demo video (v2: two real cases, voice then gesture).

    uv run --no-project --with playwright python video/render.py          # everything (~2 min)
    uv run --no-project --with playwright python video/render.py 6 11    # only some segments

Sources (git-ignored, in data/video/):
  raw/IMG_7042.MOV       phone filming the app, voice order (case 1)      starts 12:29:14
  screencast_1229.webm   app agent-loop column, same run as case 1         starts 12:29:13
  raw/IMG_9310.MOV       arm, case 1 (black tea)                           starts 12:29:20
  screencast_1231.webm   app, gesture order, black tea out -> green (case 2) starts 12:31:43
  raw/IMG_9311.MOV       arm, case 2 (green tea)                           starts 12:32:12
  teleop_teabag.mp4 / station_ui.mp4   training footage
The raw footage is not in this repository; put your own recordings under data/video/ with these names.

Output: data/video/build/segNN.mp4 and data/video/build/teamote_demo.mp4.
Text: title/chapter/next/end cards in video/cards.html; subtitles, timings and crops in SEGMENTS below.
"""
import glob, os, subprocess, sys, tempfile
from pathlib import Path
from urllib.parse import urlencode

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
CARDS = (ROOT / "video/cards.html").as_uri()
V = ROOT / "data/video"
OUT = V / "build"
FPS, W, H = 30, 1920, 1080
BG = "0x111111"

S7042, S1229, S9310 = "raw/IMG_7042.MOV", "screencast_1229.webm", "raw/IMG_9310.MOV"
S1231, S9311 = "screencast_1231.webm", "raw/IMG_9311.MOV"
APP_1231 = (390, 60, 1670, 1200)       # app area of the wide gesture screencast (x, y, w, h)
ZOOM_1231 = (400, 60, 1660, 830)       # robot's line + kitchen camera, for the "black tea is gone" moment
DIALOG_1231 = (400, 80, 1010, 1300)    # just the "you" column: robot line, webcam, order card
RECEIPT_1231 = (577, 350, 1300, 731)   # "Your tea is ready" card
HEADER = 120                           # header bar height; footage goes in the 1920x960 area below it
CH = H - HEADER

STEPS = "Order|Check table|Ask you|Pick & place|Done"
C1 = {"case": "Case 1 · Voice", "scen": "Black tea? It’s in the box.", "steps": STEPS}
C2 = {"case": "Case 2 · Gesture", "scen": "Black tea? Only green left.", "steps": STEPS}
TRAIN = {"case": "How we built it", "scen": "Teach by demonstration, then train a VLA policy.", "steps": ""}

# Segments. Footage duration = (b - a) / speed.
#   card:  {"card": name, "dur": s, ...card params}
#   full:  {"src", "a", "b", "speed", "crop": (x,y,w,h) or None, "fit": "cover"|"contain", "audio": bool}
#   split: {"left": {...}, "right": {...}, "speed", "lw": left width}  (left contain, right cover)
#   hdr:   header bar (case, scenario, steps); "cur": current step (1-based)
#   subs:  [(t0, t1, text[, step])] in output seconds; a sub's step overrides "cur" while it shows
#   boxes: [(t0, x, y, w, h, colour)] outlines drawn on the footage (coords inside the 1920x960 area)
SEGMENTS = [
    {"kind": "card", "card": "title", "dur": 5},

    # ---------- Case 1: voice, black tea is there ----------
    {"kind": "card", "card": "chapter", "dur": 4, "num": "Case 1 · Voice", "title": "Say it.",
     "line": "The easy case: what you ask for is there.",
     "facts": "You ask for=Black tea|Black tea in the box?=Yes|You order by=Voice"},
    {"kind": "full", "src": S7042, "a": 0.5, "b": 8.0, "speed": 1, "audio": True, "hdr": C1, "cur": 1,
     "subs": [(0.3, 7.5, "You say: “Hi, I want to order a black tea.”")]},
    {"kind": "full", "src": S7042, "a": 18.0, "b": 26.0, "speed": 2, "hdr": C1, "cur": 2,
     "subs": [(0.2, 2.0, "It looks at the table: black tea is there.", 2),
              (2.0, 4.0, "It asks: “I’ll pick the black tea… go ahead?”", 3)]},
    {"kind": "full", "src": S7042, "a": 26.5, "b": 30.5, "speed": 1, "audio": True, "hdr": C1, "cur": 3,
     "subs": [(0.2, 4.0, "You say: “Yeah, go ahead.”")]},
    {"kind": "split", "speed": 1.5, "lw": 700, "hdr": C1, "cur": 4,
     "left": {"src": S1229, "a": 33.5, "crop": None},
     "right": {"src": S9310, "a": 26.5, "b": 48.2, "crop": (300, 0, 1160, 1080)},
     "subs": [(0.3, 10.0, "Our trained VLA policy takes the black tea from the box…"),
              (10.0, 14.4, "…and drops it in the mug.", 5)]},

    # ---------- Case 2: gesture, black tea is gone ----------
    {"kind": "card", "card": "chapter", "dur": 4, "num": "Case 2 · Gesture", "title": "Or wave.",
     "line": "The hard case: what you ask for is gone.",
     "facts": "You ask for=Black tea|Black tea in the box?=No, only green*|You order by=Hand signs"},
    {"kind": "full", "src": S1231, "a": 0.0, "b": 11.5, "speed": 1.5, "crop": APP_1231, "fit": "contain",
     "hdr": C2, "cur": 1,
     "subs": [(0.2, 2.0, "☝️  One finger: “I’d like a drink.”"),
              (2.0, 5.5, "☝️  One finger again: black tea."),
              (5.5, 7.6, "Then sugar, also by hand sign.")]},
    {"kind": "full", "src": S1231, "a": 15.0, "b": 20.0, "speed": 1, "crop": ZOOM_1231, "fit": "contain",
     "hdr": C2, "cur": 2,
     "boxes": [(0.3, 1206, 92, 682, 512, "0xF1EFEA"), (1.6, 8, 28, 1160, 128, "0xD9531E")],
     "subs": [(0.2, 1.6, "It looks at the table: no black tea left.", 2),
              (1.6, 5.0, "So instead of guessing, it asks you.", 3)]},
    {"kind": "full", "src": S1231, "a": 20.0, "b": 24.0, "speed": 1.5, "crop": APP_1231, "fit": "contain",
     "hdr": C2, "cur": 3, "subs": [(0.2, 2.67, "👍  You agree: green tea it is.")]},
    {"kind": "split", "speed": 1.25, "lw": 780, "hdr": C2, "cur": 4,
     "left": {"src": S1231, "a": 29.0, "crop": DIALOG_1231},
     "right": {"src": S9311, "a": 0.0, "b": 16.79, "crop": (380, 0, 1080, 1080)},
     "subs": [(0.3, 13.3, "Same policy, other slot: it picks the green tea.")]},
    {"kind": "full", "src": S1231, "a": 50.0, "b": 55.5, "speed": 1, "crop": RECEIPT_1231, "fit": "contain",
     "hdr": C2, "cur": 5},

    # ---------- how we built it ----------
    {"kind": "full", "src": "teleop_teabag.mp4", "a": 0.0, "b": 10.8, "speed": 1, "crop": (0, 240, 1920, 1200),
     "hdr": TRAIN, "subs": [(0.4, 10.4, "We moved the leader arm by hand; the robot copied it.")]},
    {"kind": "full", "src": "station_ui.mp4", "a": 0.0, "b": 4.16, "speed": 0.8, "crop": (0, 200, 1920, 1200),
     "hdr": TRAIN, "subs": [(0.3, 5.0, "Joints + two cameras recorded → dataset → VLA policy.")]},

    {"kind": "card", "card": "next", "dur": 6},
    {"kind": "card", "card": "end", "dur": 6},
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


def run(args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


ENC = ["-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-r", str(FPS),
       "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart"]


def seg_dur(s):
    if s["kind"] == "card":
        return s["dur"]
    src = s if s["kind"] == "full" else s["right"]
    return (src["b"] - src["a"]) / s["speed"]


def render_card(page, out, s):
    params = {k: v for k, v in s.items() if k not in ("kind", "dur")}
    open_card(page, **params)
    dur = s["dur"]
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-framerate", str(FPS), "-i", "-",
                             "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", str(dur),
                             "-vf", f"fade=in:st=0:d=0.4,fade=out:st={dur - 0.5}:d=0.5", *ENC, str(out)],
                            stdin=subprocess.PIPE)
    for i in range(int(dur * FPS)):
        page.evaluate(f"window.seek({i / FPS})")
        proc.stdin.write(page.screenshot(type="png"))
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed for {out}")


def overlay_pngs(page, s, tmp, n):
    """Transparent PNGs: the header alone (base), and header + subtitle for each sub."""
    hdr = dict(s.get("hdr", {}))
    if s.get("speed", 1) != 1:
        hdr["speed"] = f"{s['speed']:g}"

    def shot(path, text, cur):
        open_card(page, card="sub", bg="transparent", text=text, cur=cur, **hdr)
        page.screenshot(path=str(path), omit_background=True)

    base = Path(tmp) / f"o{n}_base.png"
    shot(base, "", s.get("cur", 0))
    pngs = []
    for k, sub in enumerate(s.get("subs", [])):
        t0, t1, text = sub[:3]
        p = Path(tmp) / f"o{n}_{k}.png"
        shot(p, text, sub[3] if len(sub) > 3 else s.get("cur", 0))
        pngs.append((t0, t1, p))
    return pngs, base


def place(label_in, label_out, crop, fit, bw, bh):
    """Crop a source, then fit it into a bw×bh box: cover (fill + center crop) or contain (pad on dark bg)."""
    c = f"crop={crop[2]}:{crop[3]}:{crop[0]}:{crop[1]}," if crop else ""
    if fit == "cover":
        f = f"scale={bw}:{bh}:force_original_aspect_ratio=increase,crop={bw}:{bh}"
    else:
        f = f"scale={bw}:{bh}:force_original_aspect_ratio=decrease,pad={bw}:{bh}:(ow-iw)/2:(oh-ih)/2:color={BG}"
    return f"[{label_in}]{c}{f},setsar=1[{label_out}]"


def boxes(lin, lout, s):
    """Outline boxes that appear at given times, to point at the important part of the screen."""
    f = [f"drawbox=x={x}:y={y}:w={w}:h={h}:color={c}:t=6:enable='gte(t,{t0})'"
         for t0, x, y, w, h, c in s.get("boxes", [])]
    return f"[{lin}]{','.join(f) or 'null'}[{lout}]"


def render_footage(page, out, s, tmp, n):
    dur = seg_dur(s)
    sp = s["speed"]
    inputs, chains = [], []
    if s["kind"] == "full":
        inputs += ["-ss", str(s["a"]), "-t", str(s["b"] - s["a"]), "-i", str(V / s["src"])]
        chains.append(f"[0:v]setpts=(PTS-STARTPTS)/{sp},fps={FPS}[v0]")
        chains.append(place("v0", "v1", s.get("crop"), s.get("fit", "cover"), W, CH))
        chains.append(boxes("v1", "v2", s))
        chains.append(f"[v2]pad={W}:{H}:0:{HEADER}:color={BG}[base]")
        nin = 1
    else:
        L, R, lw = s["left"], s["right"], s["lw"]
        span = R["b"] - R["a"]
        inputs += ["-ss", str(L["a"]), "-t", str(span), "-i", str(V / L["src"]),
                   "-ss", str(R["a"]), "-t", str(span), "-i", str(V / R["src"])]
        chains.append(f"[0:v]setpts=(PTS-STARTPTS)/{sp},fps={FPS},tpad=stop_mode=clone:stop_duration=30[l0]")
        chains.append(f"[1:v]setpts=(PTS-STARTPTS)/{sp},fps={FPS}[r0]")
        chains.append(place("l0", "l1", L.get("crop"), "contain", lw, CH))
        chains.append(place("r0", "r1", R.get("crop"), "cover", W - lw - 8, CH))
        chains.append(f"color=c={BG}:s={W}x{H}:r={FPS}:d={dur}[bg]")
        chains.append(f"[bg][l1]overlay=0:{HEADER}:shortest=1[b1]")
        chains.append(f"[b1][r1]overlay={lw + 8}:{HEADER}[base]")
        nin = 2

    pngs, tag = overlay_pngs(page, s, tmp, n)
    # header for the whole segment, then each subtitle (header + text) faded in/out at its time
    inputs += ["-loop", "1", "-framerate", str(FPS), "-t", str(dur), "-i", str(tag)]
    chains.append(f"[{nin}:v]format=rgba[tg]")
    chains.append("[base][tg]overlay=0:0:shortest=1[c0]")
    cur = "c0"
    for k, (t0, t1, p) in enumerate(pngs):
        idx = nin + 1 + k
        t1 = min(t1, dur - 0.1)
        inputs += ["-loop", "1", "-framerate", str(FPS), "-t", str(dur), "-i", str(p)]
        fin = f"fade=in:st={t0}:d=0.25:alpha=1," if t0 > 0.05 else ""
        fout = f",fade=out:st={max(t0 + 0.25, t1 - 0.25)}:d=0.25:alpha=1" if t1 < dur - 0.15 else ""
        chains.append(f"[{idx}:v]format=rgba,{fin}null{fout}[s{k}]")
        chains.append(f"[{cur}][s{k}]overlay=0:0:shortest=1[c{k + 1}]")
        cur = f"c{k + 1}"
    chains.append(f"[{cur}]format=yuv420p[vout]")

    if s.get("audio") and sp == 1:
        chains.append(f"[0:a]asetpts=PTS-STARTPTS,afade=in:d=0.2,afade=out:st={dur - 0.3}:d=0.3,"
                      f"aresample=48000,apad[aout]")
        amap = "[aout]"
    else:
        inputs += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        amap = f"{nin + 1 + len(pngs)}:a"
    run([*inputs, "-filter_complex", ";".join(chains), "-map", "[vout]", "-map", amap,
         "-t", f"{dur:.3f}", *ENC, str(out)])


def main():
    only = {int(a) for a in sys.argv[1:]}
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p, tempfile.TemporaryDirectory() as tmp:
        browser = p.chromium.launch(executable_path=chrome_path())
        page = browser.new_page(viewport={"width": W, "height": H})
        for n, s in enumerate(SEGMENTS, 1):
            if only and n not in only:
                continue
            out = OUT / f"seg{n:02d}.mp4"
            print(f"seg {n:2d}  {s['kind']:5s}  {seg_dur(s):5.1f}s  -> {out.relative_to(ROOT)}", flush=True)
            if s["kind"] == "card":
                render_card(page, out, s)
            else:
                render_footage(page, out, s, tmp, n)
        browser.close()

    parts = [OUT / f"seg{n:02d}.mp4" for n in range(1, len(SEGMENTS) + 1)]
    if all(f.exists() for f in parts):
        lst = OUT / "concat.txt"
        lst.write_text("".join(f"file '{f.name}'\n" for f in parts))
        final = OUT / "teamote_demo.mp4"
        run(["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(final)])
        total = sum(seg_dur(s) for s in SEGMENTS)
        print(f"demo -> {final.relative_to(ROOT)}  ({int(total) // 60}:{int(total) % 60:02d})")


if __name__ == "__main__":
    main()
