# TeaMote demo video — script

About 2 minutes, English subtitles (the judges and the poster are in English). The lines are taken from the poster, so the video and the poster say the same thing.
Status: ✅ footage already exists · 🎥 still needs to be shot. All footage goes in `data/video/` (git-ignored).

| # | Time | Shot | Subtitle / voiceover | Footage | |
|---|---|---|---|---|---|
| 1 | 0:00–0:06 | Black title card: **TeaMote** | "Wave, or say it. Your robot makes the tea." | Title card | 🎥 |
| 2 | 0:06–0:14 | Someone sitting away from the table raises two fingers at the laptop | "For anyone who can't easily get up." | Phone | 🎥 |
| 3 | 0:14–0:30 | App screen: ☝️ start order → ✌️ green tea → ✊ no sugar; the robot avatar speaks its questions | "Order with a gesture…" | OBS full-screen recording of the app | 🎥 |
| 4 | 0:30–0:36 | Same order by voice: "black tea, one sugar" | "…or just say it." | OBS | 🎥 |
| 5 | 0:36–0:44 | The agent calls look(), shows the table photo, then the confirm step; the user shows 👍 | "It looks first, and nothing moves until you confirm." | OBS | 🎥 |
| 6 | 0:44–1:10 | **Main shot**: the arm takes a tea bag out of the box and puts it in the cup; the app timeline as an inset in a corner | "A VLA policy we trained turns camera frames into actions." | Phone (arm) + OBS (app) | 🎥 |
| 7 | 1:10–1:18 | look() checks the result; the mug icon fills; receipt card | "Then it checks its own work and reports back." | OBS | 🎥 |
| 8 | 1:18–1:26 | Someone removes the cup or tips it over → ⚡ "change detected" → the agent asks a human | "When the world changes, it notices." | Phone + OBS | 🎥 |
| 9 | 1:26–1:32 | Open palm ✋ while the arm is moving → the arm stops | "An open palm stops it." | Phone | 🎥 |
| 10 | 1:32–1:44 | Teleop: someone moves the leader arm by hand and the follower copies it | "We taught it by demonstration, move for move." | `teleop_teabag.mp4` | ✅ |
| 11 | 1:44–1:50 | Station UI: 3D arm + two camera views | "Joints and two cameras recorded → dataset → VLA." | `station_ui.mp4` | ✅ |
| 12 | 1:50–1:56 | List animation: Tea (NOW) → Coffee → Breakfast → Medicine reminders | "Same agent, new skills." | Title card | 🎥 |
| 13 | 1:56–2:02 | Team OOD + names + Built with + repo link | — | Title card | 🎥 |

## Recording the 🎥 shots

```bash
# The real-arm app (shots 3–9), opened full screen in the browser at http://localhost:8000
uv run python -m kitchen_agent.app --robot station --camera /dev/video4 --planner gemini

# If the arm is busy or unstable: shot 8 can use the sim scenarios (press D → dropdown: no_cup / cup_tipped)
uv run python -m kitchen_agent.app --planner gemini
```

- Record shots 3–9 in **one take**: OBS records the screen while the phone films the arm. At the start of the take, clap once in front of both so the two recordings can be lined up in the edit.
- Shot 6 only needs one clean success. Do several runs, keep the best one, and write every run's result in `logs/` (success or failure, and why).
- Shot 8 is what the judges care about most (the agent handles changes), so it is worth its own take.
- Shots 10 and 11 come from the two phone clips (IMG_7019 / IMG_7029) and are already converted to mp4.

## Rendered pieces (no new footage needed)

```bash
uv run --no-project --with playwright python video/render.py          # all shots + rough cut (~1 min)
uv run --no-project --with playwright python video/render.py 1 13     # only re-render some shots
```

- Output goes to `data/video/build/`: `shot01.mp4` … `shot13.mp4` (1920×1080 / 30fps) and `rough_cut.mp4` (2:02, already in final timing)
- Shots 1, 12 and 13 are animated title cards in the poster's style. Their text lives in [video/cards.html](../video/cards.html)
- Shots 10 and 11 are the real footage, cropped to 16:9 with subtitles and a corner label burned in
- 🎥 shots are placeholder cards that say what to shoot, plus the planned subtitle. Once the footage is shot, replace each card with it in the editor
- Subtitles, durations and crop offsets are in `SHOTS` at the top of [video/render.py](../video/render.py)

## Editing

Kdenlive (Linux) or CapCut. Cut the clips in table order, add subtitles and music, export at 1080p. If the video runs too long, cut shots 4 and 12 first.
