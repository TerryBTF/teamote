#!/usr/bin/env bash
# Quick laptop sanity check before the hackathon. Read-only: prints status, changes nothing.
set -u
ok()   { printf '  [ok]   %s\n' "$*"; }
warn() { printf '  [warn] %s\n' "$*"; }

echo "== System"; uname -sm
echo "== Python / tooling"
command -v python3 >/dev/null && ok "python3 $(python3 -c 'import sys;print(".".join(map(str,sys.version_info[:3])))')" || warn "python3 missing"
python3 -c 'import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)' 2>/dev/null || warn "Python < 3.10"
command -v uv  >/dev/null && ok "uv $(uv --version 2>/dev/null)" || warn "uv missing (https://docs.astral.sh/uv/)"
command -v git >/dev/null && ok "git" || warn "git missing"
command -v ffmpeg >/dev/null && ok "ffmpeg" || warn "ffmpeg missing (needed for video datasets)"

echo "== Hugging Face"
if command -v hf >/dev/null; then
  hf auth whoami >/dev/null 2>&1 && ok "hf logged in" || warn "hf CLI present but not logged in (hf auth login)"
else warn "hf CLI missing (pip install -U huggingface_hub)"; fi

echo "== LeRobot"
LEROBOT_ENV="${LEROBOT_ENV:-$HOME/lerobot-env}"
if command -v lerobot-teleoperate >/dev/null; then ok "lerobot CLI on PATH"
elif [ -x "$LEROBOT_ENV/bin/lerobot-teleoperate" ]; then ok "lerobot in $LEROBOT_ENV (activate: source $LEROBOT_ENV/bin/activate)"
else warn "lerobot not found (set LEROBOT_ENV=/path/to/venv if installed elsewhere)"; fi

echo "== NormaCore Station"
STATION_DIR="${STATION_DIR:-$HOME/tools/station}"
if command -v station >/dev/null; then ok "station on PATH"
elif [ -x "$STATION_DIR/station" ]; then ok "station in $STATION_DIR ($("$STATION_DIR/station" --version 2>/dev/null))"
else warn "station binary not found (set STATION_DIR=/dir/with/station if elsewhere)"; fi
NORMA_CORE="${NORMA_CORE:-$HOME/norma-core}"
[ -d "$NORMA_CORE/.git" ] && ok "norma-core repo at $NORMA_CORE" || warn "norma-core repo not found (git clone https://github.com/norma-core/norma-core; set NORMA_CORE=path)"

echo "== Serial / USB"
if [ "$(uname -s)" = "Linux" ]; then
  id -nG | grep -qw dialout && ok "user in dialout group" || warn "not in dialout: sudo usermod -a -G dialout \$USER, then re-login"
  ls /dev/ttyACM* /dev/ttyUSB* 2>/dev/null | grep . || echo "  (no serial devices plugged in)"
  ls /dev/video* 2>/dev/null | grep . || echo "  (no cameras found)"
else
  ls /dev/tty.usbmodem* 2>/dev/null || echo "  (no serial devices plugged in)"
fi

echo "== GPU (optional, training is on HF GPUs)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "  (no local NVIDIA GPU)"
