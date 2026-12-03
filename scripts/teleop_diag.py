"""Record leader/follower during teleop and diagnose lag + drift per joint.

Run while teleop is running, then move the leader normally (big and small moves) for the whole window:

    cd ~/norma-core/software/station/examples/st3215-remote-teleop-py
    uv run python ~/Documents/embodied-north-star-hackathon/scripts/teleop_diag.py --seconds 40

For every joint it reports:
  lag      time shift (ms) that best aligns follower motion to leader motion
  err      |desired goal - follower position| (deg): mean, first 1/3 vs last 1/3 (drift), max
  cmd_gap  |desired goal - goal register| (deg): teleop did NOT send the new goal (deadband / over-current hold)
  servo    |goal register - position| (deg): goal was sent but the servo did not get there (speed / load)
  oc%      % of samples with current >= teleop current_threshold (over-current protection active)
The raw trace is saved as CSV next to the script output (data/diag/) for later inspection.
"""

import argparse
import asyncio
import csv
import logging
import os
import sys
import time
from pathlib import Path

NORMA_CORE = Path(os.environ.get("NORMA_CORE", Path.home() / "norma-core"))
TELEOP_DIR = NORMA_CORE / "software/station/examples/st3215-remote-teleop-py"
sys.path.insert(0, str(NORMA_CORE))
sys.path.insert(0, str(TELEOP_DIR))

from software.station.shared.station_py import new_station_client  # noqa: E402
from target.gen_python.protobuf.drivers.st3215 import st3215  # noqa: E402
from config import MotorConfig  # noqa: E402
from mirror import get_steps_range, normalize_position, shortest_distance  # noqa: E402
from state import find_bus, parse_motor_state  # noqa: E402

D = 360 / 4096
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "diag"
logger = logging.getLogger("diag")


def desired_goal(L, F, cfg):
    lp = normalize_position(L.present_position, L.range_min, L.range_max, cfg)
    usable = get_steps_range(F.range_min, F.range_max, cfg) - 2 * cfg.safety_margin
    return (F.range_min + int(lp / 100.0 * usable) + cfg.safety_margin) % cfg.max_steps, lp


def signed(a, b, cfg):
    d = (a - b) % cfg.max_steps
    return d - cfg.max_steps if d > cfg.max_steps // 2 else d


def best_lag(t, lead, foll, max_lag_s=1.0, step_s=0.02):
    """Shift (s) of follower vs leader that minimises mean |diff|; uses linear interpolation."""
    import bisect
    if len(t) < 20:
        return None
    best, best_s = None, 0.0
    s = 0.0
    while s <= max_lag_s:
        tot, n = 0.0, 0
        for i, ti in enumerate(t):
            tj = ti + s
            if tj > t[-1]:
                break
            j = bisect.bisect_left(t, tj)
            if j == 0 or j >= len(t):
                continue
            a = (tj - t[j - 1]) / (t[j] - t[j - 1])
            f = foll[j - 1] + a * (foll[j] - foll[j - 1])
            tot += abs(f - lead[i])
            n += 1
        if n:
            m = tot / n
            if best is None or m < best:
                best, best_s = m, s
        s += step_s
    return best_s


def extract(entry, args, cfg):
    """-> (follower bus monotonic seconds, rows) or None."""
    s = st3215.InferenceStateReader(entry.Data)
    lb, fb = find_bus(s, args.leader), find_bus(s, args.follower)
    if lb is None or fb is None:
        return None
    fmotors = fb.get_motors() or []
    if not fmotors:
        return None
    stamp = fmotors[0].get_monotonic_stamp_ns() / 1e9
    Ls = {m.get_id(): parse_motor_state(m) for m in lb.get_motors() or []}
    rows = []
    for m in fmotors:
        F = parse_motor_state(m)
        L = Ls.get(m.get_id())
        if L is None:
            continue
        torque = bytes(m.get_state())[0x28] if len(bytes(m.get_state())) > 0x28 else 0
        g, lp = desired_goal(L, F, cfg)
        fp = normalize_position(F.present_position, F.range_min, F.range_max, cfg)
        rows.append(dict(t=0.0, j=m.get_id(), lpct=round(lp, 2), fpct=round(fp, 2), desired=g,
                         goal_reg=F.target_position, pos=F.present_position, cur=F.current,
                         lraw=L.present_position, torque=torque))
    return stamp, rows


async def collect_live(client, args, cfg):
    q: asyncio.Queue = asyncio.Queue()
    client.follow("st3215/inference", q)
    rows, t0, last = [], None, -1.0
    print(f"Recording {args.seconds:.0f}s — move the leader now (big + small moves, some fast, some slow)...", flush=True)
    while True:
        r = extract(await q.get(), args, cfg)
        if r is None:
            continue
        stamp, rs = r
        t0 = stamp if t0 is None else t0
        now = stamp - t0
        if now > args.seconds:
            break
        if now - last < args.dt:
            continue
        last = now
        for x in rs:
            x["t"] = round(now, 3)
        rows += rs
        sys.stdout.write(f"\r  {now:4.1f}s / {args.seconds:.0f}s")
        sys.stdout.flush()
    print()
    return rows


async def collect_history(client, args, cfg):
    """Read the last --history minutes of st3215/inference from Station storage."""
    rate = 820  # st3215/inference entries per second on this setup (2 buses)
    back = int(args.history * 60 * rate)
    step = max(1, int(rate * args.dt))
    print(f"Reading last ~{args.history:.1f} min of history (≈{back} entries, step {step})...", flush=True)
    qr = client.read_from_tail("st3215/inference", back.to_bytes(8, "little"), back // step + 1, step, 256)
    rows, t0 = [], None
    while True:
        e = await qr.data.get()
        if e is None:
            break
        r = extract(e, args, cfg)
        if r is None:
            continue
        stamp, rs = r
        t0 = stamp if t0 is None else t0
        for x in rs:
            x["t"] = round(stamp - t0, 3)
        rows += rs
    if qr.err:
        print(f"read error: {qr.err}")
    # keep only samples while teleop was driving the follower
    rows = [x for x in rows if x["torque"]]
    print(f"{len(rows) // 8} samples with follower torque on, span {rows[-1]['t'] - rows[0]['t']:.0f}s" if rows else "no torque-on samples")
    return rows


async def main(args):
    cfg = MotorConfig()
    client = await new_station_client(args.server, logger)
    rows = await (collect_history(client, args, cfg) if args.history else collect_live(client, args, cfg))
    if not rows:
        os._exit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"teleop_diag_{time.strftime('%H%M%S')}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'J':>3} {'move°':>6} {'lag ms':>7} | {'err mean':>8} {'1st⅓':>6} {'last⅓':>6} {'max':>6} | "
          f"{'cmd_gap':>7} {'servo':>6} {'oc%':>5}")
    for mid in sorted({r['j'] for r in rows}):
        R = [r for r in rows if r['j'] == mid]
        t = [r['t'] for r in R]
        err = [abs(signed(r['desired'], r['pos'], cfg)) * D for r in R]
        gap = [abs(signed(r['desired'], r['goal_reg'], cfg)) * D for r in R]
        srv = [abs(signed(r['goal_reg'], r['pos'], cfg)) * D for r in R]
        thr = cfg.get_current_threshold(mid)
        oc = 100.0 * sum(1 for r in R if thr and r['cur'] >= thr) / len(R)
        move = (max(r['lpct'] for r in R) - min(r['lpct'] for r in R))
        lag = best_lag(t, [r['lpct'] for r in R], [r['fpct'] for r in R]) if move > 5 else None
        n3 = max(1, len(R) // 3)
        mean = lambda xs: sum(xs) / len(xs)
        lag_s = f"{lag * 1000:6.0f}" if lag is not None else "     -"
        print(f"M{mid:<2} {move:5.0f}% {lag_s:>7} | {mean(err):7.1f}° {mean(err[:n3]):5.1f}° {mean(err[-n3:]):5.1f}° "
              f"{max(err):5.1f}° | {mean(gap):6.1f}° {mean(srv):5.1f}° {oc:4.0f}%")
    # error over time (all arm joints M1-M7), in 30 s buckets: does it grow across the session?
    t_end = rows[-1]["t"]
    print("\nmean error of M1-M7 over time (30 s buckets):")
    b = 0.0
    while b < t_end:
        R = [r for r in rows if b <= r["t"] < b + 30 and r["j"] <= 7]
        if R:
            e = sum(abs(signed(r["desired"], r["pos"], cfg)) for r in R) / len(R) * D
            print(f"  {b:5.0f}-{b + 30:<5.0f}s  {e:5.1f}°  " + "#" * int(e * 4))
        b += 30
    print(f"\nraw trace: {path}")
    os._exit(0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="localhost")
    p.add_argument("--leader", default="5B61034821")
    p.add_argument("--follower", default="5B61034577")
    p.add_argument("--seconds", type=float, default=40)
    p.add_argument("--dt", type=float, default=0.02, help="sample period (s)")
    p.add_argument("--history", type=float, default=0, help="analyse the last N minutes from Station storage instead of recording live")
    try:
        asyncio.run(main(p.parse_args()))
    except KeyboardInterrupt:
        pass
