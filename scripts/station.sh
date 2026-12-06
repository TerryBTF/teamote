#!/usr/bin/env bash
# NormaCore Station control: start / stop / restart / status / log / cams.
#
#   scripts/station.sh restart     # e.g. after (re)plugging a camera: Station ignores cameras it
#                                  # could not open at hotplug ("Failed to open device ...: -3")
#   scripts/station.sh status      # pid, ports, which cameras opened
#   scripts/station.sh log         # follow run.log
#   scripts/station.sh cams        # what the Claude agent's camera_capture sees (voice_agent.camera)
#
# Station runs detached in the background (survives closing the terminal), logging to
# $STATION_DIR/run.log; the previous logs are kept as run.log.prev, run.log.prev2, ... run.log.prev10.
# Stopping Station cuts teleop / policies off the arm: hold the follower arm first.
set -euo pipefail

STATION_DIR="${STATION_DIR:-$HOME/tools/station}"
STATION_ARGS="${STATION_ARGS:---web --tcp --max-queue-disk-size 1000G}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG="$STATION_DIR/run.log"

pid() { pgrep -f '^\./station( |$)|/station --' | head -1 || true; }

listening() { ss -ltn 2>/dev/null | grep -q ":8888 "; }

rotate_log() {
  [[ -f "$LOG" ]] || return 0
  for i in 9 8 7 6 5 4 3 2; do
    [[ -f "$LOG.prev$i" ]] && mv -f "$LOG.prev$i" "$LOG.prev$((i + 1))"
  done
  [[ -f "$LOG.prev" ]] && mv -f "$LOG.prev" "$LOG.prev2"
  mv -f "$LOG" "$LOG.prev"
}

cameras() {
  # camera lines from the current run.log: opened / failed
  [[ -f "$LOG" ]] || return 0
  grep -E 'usbvideo::(pipeline|linux)' "$LOG" | grep -vE 'format: |disk_monitor' \
    | grep -E 'Discovered new camera|Failed to open|ignoring camera|Stopped streaming|Started' \
    | tail -n "${1:-12}" | sed -E 's/^\[[^ ]+ +([A-Z]+) +[^]]+\] /  \1 /'
}

start() {
  if [[ -n "$(pid)" ]]; then
    echo "Station already running (pid $(pid))."; return 0
  fi
  [[ -x "$STATION_DIR/station" ]] || { echo "no Station binary at $STATION_DIR/station (set STATION_DIR)"; exit 1; }
  rotate_log
  cd "$STATION_DIR"
  # shellcheck disable=SC2086
  setsid nohup ./station $STATION_ARGS >>"$LOG" 2>&1 < /dev/null &
  echo -n "Starting Station ($STATION_DIR, $STATION_ARGS) "
  for _ in $(seq 1 60); do
    if listening; then break; fi
    if [[ -z "$(pid)" ]]; then echo; echo "Station exited; last log lines:"; tail -20 "$LOG"; exit 1; fi
    echo -n "."; sleep 0.5
  done
  listening || { echo; echo "Station did not open :8888 within 30 s; see $LOG"; exit 1; }
  sleep 3   # let usb-video open the cameras
  echo " up (pid $(pid)). Web UI http://localhost:8889, TCP :8888"
  echo "Cameras:"; cameras
  if grep -q 'Failed to open' "$LOG"; then
    echo "  (a failure on the laptop's Integrated Camera is expected: it stays with the OS for the browser)"
  fi
}

stop() {
  local p; p="$(pid)"
  if [[ -z "$p" ]]; then echo "Station not running."; return 0; fi
  echo -n "Stopping Station (pid $p) "
  kill -INT "$p" 2>/dev/null || true
  for _ in $(seq 1 20); do
    kill -0 "$p" 2>/dev/null || { echo " stopped."; return 0; }
    echo -n "."; sleep 0.5
  done
  kill -TERM "$p" 2>/dev/null || true; sleep 2
  kill -0 "$p" 2>/dev/null && kill -KILL "$p" 2>/dev/null || true
  echo " stopped (forced)."
}

status() {
  local p; p="$(pid)"
  if [[ -z "$p" ]]; then echo "Station: not running"; return 0; fi
  echo "Station: running, pid $p, since $(ps -o lstart= -p "$p")"
  echo "  $(listening && echo 'TCP :8888 listening' || echo 'TCP :8888 NOT listening'), web http://localhost:8889"
  echo "Camera events in run.log:"; cameras 8
}

cams() {
  cd "$REPO"
  if [[ -x .venv/bin/python ]]; then .venv/bin/python -m voice_agent.camera "$@"
  else uv run python -m voice_agent.camera "$@"; fi
}

case "${1:-status}" in
  start) start ;;
  stop) stop ;;
  restart) stop; sleep 1; start ;;
  status) status ;;
  log) tail -f "$LOG" ;;
  cams) shift; cams "$@" ;;
  *) echo "usage: $0 {start|stop|restart|status|log|cams [--save DIR]}"; exit 2 ;;
esac
