"""Replay a recorded approach through the full stopping chain.

Chain under test: tracker -> width -> distance model -> approach guard -> speed.
The recording is a hand-pushed approach, so the guard's output is not fed back
into the robot; what this measures is whether the chain *would* have stopped,
where, and how much runway was left when it did.

Usage:
    python replay_approach.py --sequence frames/seq_162738 \
        --init 272 161 389 216 --model scope_range_model.json --stop-at 0.60
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import approach_guard
import scope_tracker


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", required=True, type=Path)
    ap.add_argument("--init", nargs=4, type=float, required=True)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--stop-at", type=float, default=0.60)
    ap.add_argument("--slow-at", type=float, default=1.20)
    ap.add_argument("--fps", type=float, default=25.0)
    args = ap.parse_args(argv)

    model = json.loads(args.model.read_text(encoding="utf-8"))
    files = sorted(args.sequence.glob("*.jpg"))
    if not files:
        raise SystemExit("empty sequence")

    tracker = scope_tracker.ScopeTracker(tuple(args.init))
    tracker.init_template(scope_tracker.load_gray(files[0]))
    guard = approach_guard.ApproachGuard(
        approach_guard.GuardConfig(stop_at_m=args.stop_at, slow_at_m=max(args.slow_at, args.stop_at + 0.2))
    )

    rows = []
    t = 0.0
    dt = 1.0 / args.fps
    for f in files:
        rec = tracker.update(scope_tracker.load_gray(f))
        dist = None
        if rec["found"]:
            dist = model["A_px_m"] / max(rec["w"], 1e-6) - model["setback_m"]
        speed = guard.update(dist, now_s=t, measured_at_s=t)
        rows.append({"frame": f.stem, "t": t, "w": rec["w"], "dist": dist,
                     "speed": speed, "conf": rec["conf"], "reason": guard.state.last_reason})
        t += dt

    d = [r["dist"] for r in rows if r["dist"] is not None]
    if not d:
        print("tracker never produced a distance")
        return 2

    stop_row = next((r for r in rows
                     if r["dist"] is not None and r["speed"] == 0.0 and r["t"] > 1.0), None)
    print(f"frames {len(rows)}  tracked {len(d)}/{len(rows)}")
    print(f"distance  start {d[0]:.2f} m   end {d[-1]:.2f} m   min {min(d):.2f} m")
    if stop_row:
        m = next(r for r in rows if r["dist"] is not None and abs(r["dist"] - min(d)) < 1e-9)
        print(f"stop command at t={stop_row['t']:.2f}s frame {stop_row['frame']} "
              f"when distance was {stop_row['dist']:.2f} m ({stop_row['reason']})")
        print(f"closest approach reached: {min(d):.2f} m "
              f"(runway left {min(d) - 0.0:.2f} m to the table edge)")
    else:
        print("guard never commanded a stop in this clip")

    # approach speed estimate from the tracked distance alone
    ts = np.array([r["t"] for r in rows if r["dist"] is not None])
    ds = np.array(d)
    if len(ds) > 10:
        speeds = -(np.diff(ds) / dt)
        print(f"estimated approach speed: median {np.median(speeds):.3f} m/s, "
              f"max {speeds.max():.3f} m/s")

    print("\nsample of the chain:")
    print(f"{'frame':>6} {'t':>6} {'w':>6} {'dist':>6} {'speed':>6}  reason")
    step = max(1, len(rows) // 15)
    for r in rows[::step]:
        dist = f"{r['dist']:6.3f}" if r["dist"] is not None else "  ----"
        print(f"{r['frame']:>6} {r['t']:6.2f} {r['w']:6.1f} {dist} {r['speed']:6.3f}  {r['reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
