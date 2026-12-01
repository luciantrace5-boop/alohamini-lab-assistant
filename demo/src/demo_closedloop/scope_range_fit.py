"""Fit the "bounding-box width -> distance" model for the demo target.

Model
-----
For a rigid object of known width W seen by a fixed camera of focal length f,
the projected width is

    w_px = A / D          where  A = f * W  (pixels * metres)

and D is the distance from the camera.  The tape measures the distance from the
robot's frontmost point to the table edge, which differs from D by the object's
setback s behind the edge (a constant for a fixed table):

    d_edge = D - s  =>  w_px = A / (d_edge + s)

So two parameters, A and s, fitted from several tape positions.  This survives
the lift sagging: the width depends on distance only, not on camera height.

The fit also reports the pixel width that corresponds to a given stop distance,
which is what the runtime guard compares against.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def fit_width_model(distances_m: np.ndarray, widths_px: np.ndarray) -> dict:
    """Least-squares fit of w = A / (d + s) by 1-D search over s."""
    if len(distances_m) < 2:
        raise ValueError("need at least 2 measured positions")
    if np.any(widths_px <= 0):
        raise ValueError("widths must be positive")

    def cost(s: float) -> tuple[float, float]:
        denom = distances_m + s
        if np.any(denom <= 0.05):
            return (float("inf"), 0.0)
        # A is linear given s: A = sum(w * 1/d) / sum(1/d^2)
        inv = 1.0 / denom
        A = float(np.sum(widths_px * inv) / np.sum(inv * inv))
        pred = A * inv
        resid = pred - widths_px
        return (float(np.sum(resid ** 2)), A)

    grid = np.linspace(-0.4, 1.5, 3801)
    costs = [cost(s)[0] for s in grid]
    best_s = float(grid[int(np.argmin(costs))])
    _, best_A = cost(best_s)

    pred = best_A / (distances_m + best_s)
    resid = pred - widths_px
    rel = resid / widths_px

    return {
        "A_px_m": best_A,
        "setback_m": best_s,
        "rms_px": float(np.sqrt(np.mean(resid ** 2))),
        "max_abs_px": float(np.max(np.abs(resid))),
        "max_rel_err": float(np.max(np.abs(rel))),
        "predicted_px": pred.tolist(),
        "n_points": int(len(distances_m)),
        "distance_range_m": [float(distances_m.min()), float(distances_m.max())],
    }


def width_at_distance(model: dict, d_edge_m: float) -> float:
    return model["A_px_m"] / (d_edge_m + model["setback_m"])


def distance_from_width(model: dict, w_px: float) -> float:
    return model["A_px_m"] / w_px - model["setback_m"]


def selftest() -> int:
    true_A, true_s = 176.4, 0.20
    d = np.array([0.50, 0.70, 1.00, 1.50])
    w = true_A / (d + true_s)
    noisy = w + np.random.default_rng(11).normal(0, 1.2, w.shape)
    m = fit_width_model(d, noisy)
    print(f"  A={m['A_px_m']:.1f} (true {true_A}), s={m['setback_m']:.3f} "
          f"(true {true_s}), rms={m['rms_px']:.2f} px")
    worst = 0.0
    for dd in (0.45, 0.60, 1.20):
        ww = width_at_distance(m, dd)
        back = distance_from_width(m, ww)
        worst = max(worst, abs(back - dd))
    print(f"  round-trip worst error: {worst*100:.2f} cm")
    ok = abs(m["A_px_m"] - true_A) < 6 and abs(m["setback_m"] - true_s) < 0.06 and worst < 0.01
    print("selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")

    p_fit = sub.add_parser("fit")
    p_fit.add_argument("--points", required=True, type=Path,
                       help='JSON {"points":[{"d_m":0.5,"w_px":252}, ...]}')
    p_fit.add_argument("--out", required=True, type=Path)
    p_fit.add_argument("--stop-m", type=float, action="append", default=None,
                       help="stop distance(s) to report the trigger width for")

    p_read = sub.add_parser("read")
    p_read.add_argument("--model", required=True, type=Path)
    p_read.add_argument("--w", required=True, type=float)

    args = ap.parse_args(argv)
    if args.cmd == "selftest":
        return selftest()

    if args.cmd == "fit":
        data = json.loads(args.points.read_text(encoding="utf-8"))
        d = np.array([p["d_m"] for p in data["points"]], dtype=float)
        w = np.array([p["w_px"] for p in data["points"]], dtype=float)
        model = fit_width_model(d, w)
        model["source"] = str(args.points)
        stops = args.stop_m or [0.45]
        model["stop_rows"] = {f"{s:.2f}": width_at_distance(model, s) for s in stops}
        args.out.write_text(json.dumps(model, indent=2), encoding="utf-8")
        print(f"model: w_px = {model['A_px_m']:.2f} / (d + {model['setback_m']:.3f})")
        print(f"  fitted over {model['n_points']} points, "
              f"d in [{model['distance_range_m'][0]:.2f}, {model['distance_range_m'][1]:.2f}] m")
        print(f"  rms {model['rms_px']:.2f} px, max {model['max_abs_px']:.2f} px "
              f"({model['max_rel_err']*100:.1f}% rel)")
        for dd, ww, pp in zip(d, w, model["predicted_px"]):
            print(f"    d={dd:.2f}  measured {ww:6.1f} px  predicted {pp:6.1f} px  "
                  f"err {pp-ww:+5.1f}")
        for s, ww in model["stop_rows"].items():
            print(f"  stop at {s} m -> trigger when width reaches {ww:.0f} px")
        if model["rms_px"] > 6.0:
            print("WARNING: residuals above 6 px - the target or the table changed between shots")
            return 2
        return 0

    if args.cmd == "read":
        model = json.loads(args.model.read_text(encoding="utf-8"))
        print(f"width {args.w:.1f} px -> {distance_from_width(model, args.w):.3f} m from the table edge")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
