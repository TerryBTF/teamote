# On-site hardware map (2026-12-03)

| Role | Port | Bus serial (Station) | by-id | Rail | Motors |
|---|---|---|---|---|---|
| **Follower** | `/dev/ttyACM0` | `5B61034577` | `usb-1a86_USB_Single_Serial_5B61034577-if00` | 12.4 V | M1–M8 |
| **Leader**   | `/dev/ttyACM1` | `5B61034821` | `usb-1a86_USB_Single_Serial_5B61034821-if00` | 7.6 V  | M1–M8 |

`ttyACM*` numbers can swap after replugging: **always use the bus serial** (the follower is the 12 V one).
Re-check with `scripts/probe_buses.py` (prints voltage per bus).

## Cameras
| Device | Name | USB id | USB path |
|---|---|---|---|
| `/dev/video2` | USB Camera (CN02KX4NLG…) — **wrist cam** (sees gripper jaws); Station id `7749:521:3:8` | `1e45:0209` | 1.4.1 |
| `/dev/video4` | KD-USB Cameras (Sonix) — table cam?; Station id `11391:19040:3:9`; streams at 10 FPS but frames are **black** (check lens cap / aim / light) | `2c7f:4a60` | 1.4.2 |
| `/dev/video0` | Integrated laptop camera (not used) | `30c9:00a6` | — |

Station's `usb-video` driver opens cameras through libusb, so it needs `configs/99-station-cameras.rules`
installed (otherwise the log shows `Failed to open device for camera ...: -3`).

## Teleop (Station path) — use our fork in `src/teleop/`
The norma-core example maps each joint by **% of calibrated arc**; when the two arms' arcs differ
(here M5: 279° vs 339°, M7: 356° vs 272°) the follower drifts off by up to 30° depending on pose.
`src/teleop` maps M1–M7 by **raw encoder angle** (+ per-joint offset, clamped to the follower arc).
The gripper (M8) is binary by default: leader opened > 20 % → follower open (2822), else closed (1230);
`--gripper-proportional` makes it follow proportionally.
```bash
uv run --project ~/norma-core/software/station/examples/st3215-remote-teleop-py \
  python ~/Documents/embodied-north-star-hackathon/src/teleop/main.py \
  --leader-server localhost --leader-bus 5B61034821 --follower-server localhost --follower-bus 5B61034577
```
Offsets: `configs/teleop_offsets.json` is used automatically. To capture new ones, stop teleop, then run the same
command with `--capture-offsets leader` (leader posed), pose the follower to match, and run again with
`--capture-offsets follower`. If both arms are already in the same pose, `--capture-offsets both` does it in one step.
The committed offsets were captured under the 12-03 calibration below; after a recalibration, restore it or capture
again. `--mapping percent` = original behaviour. All flags: [src/teleop/README.md](../src/teleop/README.md).
The arms must be calibrated. Do **not** recalibrate the follower in the web UI: the Calibrate page zeroes the servo
offsets, and the recorded datasets and trained policies then no longer match the arm. Restore the recording calibration
instead (dry run first, then `--apply`):
```bash
python scripts/calibration_sync.py restore --calibration configs/follower_calibration_2026-12-03.json
```

Note: while Station runs, it detaches the kernel UVC driver, so `/dev/video2`/`/dev/video4` disappear.
Stop Station to use the cameras with LeRobot/OpenCV. Station camera ids are `vid:pid:bus:addr` (decimal),
so they change if the camera is replugged into another port.

## Recording (Station → parquet)
`station.yaml` pins the recording bus: `inference[0].st3215-bus: 5B61034577` (follower). Frames are only recorded
while the follower has torque on (= teleop running); otherwise the log shows `no_torque`.
1. Start teleop. 2. Web UI → **TAG** (start). 3. Episodes: do the task ≥ episode.duration, then keep still ≥ 8 s to reset.
4. **TAG** (end). 5. History → copy both frame numbers. 6. Export:
```bash
cd ~/tools/station && ./dataset-generator -episode.duration 20 -from <start> -to <end> -robot localhost \
  -output ~/datasets/<name> -task "<task>"
./dataset-mp4 --input ~/datasets/<name>.parquet --output ~/datasets/<name>.mp4
```
