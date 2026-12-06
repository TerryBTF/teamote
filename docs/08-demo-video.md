# TeaMote demo video

1:45, English subtitles. Two real cases, each shown as a split screen (app ↔ arm) from **the same run**:

| Case | What happens | App footage | Arm footage |
|---|---|---|---|
| 1 · Voice "Say it." | Order black tea by voice → it checks the table → asks → "yeah, go ahead" → picks black tea | `raw/IMG_7042.MOV` (12:29:14) + `screencast_1229.webm` (12:29:13) | `raw/IMG_9310.MOV` (12:29:20) |
| 2 · Gesture "Or wave." | Order black tea by gesture → it sees black tea is gone → offers green → 👍 → picks green tea → receipt | `screencast_1231.webm` (12:31:43) | `raw/IMG_9311.MOV` (12:32:12) |

## Structure

| # | Time | Content |
|---|---|---|
| 1 | 5s | Title: TeaMote. Wave, or say it. |
| 2–6 | 33s | **Case 1**: chapter card → the voice order (original sound) → confirm question (×2) → "Yeah, go ahead." (original sound) → split: agent loop + arm picks and drops black tea (×1.5) |
| 7–11 | 36s | **Case 2**: chapter card → gesture order (×1.5) → "Sorry, we're out of black tea… green tea instead?" → 👍 (×1.5) → split: app + arm picks green tea (×1.25) → receipt |
| 12–13 | 16s | How we built it: teleop demonstration + Station recording |
| 14–15 | 12s | Next skills + team / links |

Every footage shot has a header bar: which case (orange label), the scenario in one line, and step chips (Order → Check table → Ask you → Pick & place → Done) showing where we are. Sped-up parts show ▶▶ ×1.5 and so on in the header, so the judges can see nothing was faked. Each chapter card spells out the setup (what you ask for / is it in the box / how you order). In case 2 the "black tea is gone" moment is zoomed in, with boxes around the robot's question and the kitchen camera.
Only case 1 keeps the original sound: the voice order is the thing being shown. Everything else is silent, so music can go under it.

## Render

```bash
# raw footage is not in this repo: put it in data/video/ (git-ignored), file names as in video/render.py
uv run --no-project --with playwright python video/render.py        # ~2 min → data/video/build/teamote_demo.mp4
uv run --no-project --with playwright python video/render.py 9 10   # re-render only some segments
```

- Subtitles, cut points, speeds and crops are in `SEGMENTS` in [video/render.py](../video/render.py)
- The title / chapter / next / end cards are in [video/cards.html](../video/cards.html) (same fonts and colours as the poster)

## Still open
- Background music: add it in Kdenlive or CapCut under `teamote_demo.mp4` (keep the case 1 voice audible), or drop an audio file in and mix it in ffmpeg
- Shots we don't have: someone ordering from across the room, and the open palm ✋ actually stopping the arm mid-motion
