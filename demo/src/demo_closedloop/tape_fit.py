"""Fit the ground distance curve from a single tape measure photo.

The problem
-----------
The chest camera is fixed, roughly level, mounted near bench height.  For a
pinhole camera looking at *collinear* points on the floor, the pixel row is a
projective (Moebius) function of the forward distance:

    v(X) = (a*X + b) / (c*X + 1)

Three unknowns, so four or more tape readings over-determine it and four are
enough.  This is not an approximation of the camera model: for a fixed plane it
is exactly the projection, so the fit residuals tell us whether the tape
readings (or the camera mount) are trustworthy.

What it buys
------------
* ``X_at_row``: the forward distance of anything whose ground contact row we can
  see - that is the table edge.
* ``nearest_visible``: the distance at the bottom image row.  This is the number
  that decides whether floor-contact measurement can work at all for stopping.
  If it comes back as 1.8 m, a 0.5 m stop cannot be measured from the floor and
  the tabletop plane has to be used instead.

Usage
-----
    python tape_fit.py fit --points tape_points.json --out tape_fit.json
    python tape_fit.py row --fit tape_fit.json --v 395

``tape_points.json``::

    { "points": [ {"x_m": 0.4, "v_px": 452.0}, {"x_m": 0.6, "v_px": 415.0}, ... ] }
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


def fit_tape(xs: np.ndarray, vs: np.ndarray) -> dict:
    """Least-squares fit of v = (a X + b) / (c X + 1)."""
    if len(xs) < 4:
        raise ValueError("need at least 4 tape readings")
    if np.any(xs <= 0):
        raise ValueError("tape distances must be positive")
    # v*(cX + 1) = aX + b  ->  aX + b - c*(vX) = v
    A = np.column_stack([xs, np.ones_like(xs), -vs * xs])
    coef, *_ = np.linalg.lstsq(A, vs, rcond=None)
    a, b, c = (float(v) for v in coef)

    pred = (a * xs + b) / (c * xs + 1.0)
    resid = pred - vs
    rms = float(np.sqrt(np.mean(resid ** 2)))

    # sensitivity: how many metres per pixel near each reading
    sens = []
    for x, v in zip(xs, vs):
        dx = 1e-4
        v1 = (a * (x - dx) + b) / (c * (x - dx) + 1.0)
        v2 = (a * (x + dx) + b) / (c * (x + dx) + 1.0)
        dvdx = abs(v2 - v1) / (2 * dx)
        sens.append(float(1.0 / dvdx) if dvdx > 1e-9 else float("inf"))

    return {
        "a": a, "b": b, "c": c,
        "rms_px": rms,
        "max_px": float(np.max(np.abs(resid))),
        "per_point_px": [float(r) for r in resid],
        "metres_per_pixel": sens,
        "n_points": int(len(xs)),
        "x_range_m": [float(xs.min()), float(xs.max())],
    }


def row_to_distance(fit: dict, v: float) -> float:
    """Invert the fitted curve: pixel row -> forward distance, metres."""
    a, b, c = fit["a"], fit["b"], fit["c"]
    denom = c * v - a
    if abs(denom) < 1e-12:
        return float("inf")
    return float((b - v) / denom)


def distance_to_row(fit: dict, x: float) -> float:
    a, b, c = fit["a"], fit["b"], fit["c"]
    denom = c * x + 1.0
    if abs(denom) < 1e-12:
        return float("inf")
    return float((a * x + b) / denom)


def nearest_visible(fit: dict, bottom_row: float = 479.0) -> float:
    """Forward distance of the closest floor point still inside the image."""
    return row_to_distance(fit, bottom_row)


def _synthetic(h=0.90, pitch_deg=0.5, f=600.0, cx=320.0, cy=240.0):
    """Reference model used only by the self-test."""
    import math as m

    def row(x, lateral=0.0):
        # point on the floor at (x, lateral); camera at height h, pitched down
        th = m.radians(pitch_deg)
        # rotate into the camera frame (pitch down about the right axis)
        z = x * m.cos(th) + h * m.sin(th)
        y = -x * m.sin(th) + h * m.cos(th)     # positive downward distance
        if z <= 0:
            return float("nan")
        return cy + f * (y / z)

    return row


def selftest() -> int:
    row = _synthetic(h=0.90, pitch_deg=0.5, f=600.0)
    xs = np.array([0.45, 0.60, 0.80, 1.00, 1.30, 1.60, 2.00])
    vs = np.array([row(x) for x in xs])
    vs_noisy = vs + np.random.default_rng(3).normal(0, 0.4, size=vs.shape)

    fit = fit_tape(xs, vs_noisy)
    print(f"  fit rms {fit['rms_px']:.3f} px over {fit['n_points']} points")
    print(f"  nearest visible (row 479): {nearest_visible(fit):.2f} m")
    worst = 0.0
    for x in (0.45, 0.75, 1.20, 1.80, 2.50):
        v = row(x)
        got = row_to_distance(fit, v)
        worst = max(worst, abs(got - x))
        print(f"    X={x:.2f} -> row {v:6.1f} -> X'={got:.3f}  err={abs(got - x)*100:4.2f} cm")
    print(f"  nearest visible, true geometry: {row(9.99):.0f} row at 10 m (sanity)")
    ok = fit["rms_px"] < 1.5 and worst < 0.02
    print("selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")

    p_fit = sub.add_parser("fit")
    p_fit.add_argument("--points", required=True, type=Path)
    p_fit.add_argument("--out", required=True, type=Path)
    p_fit.add_argument("--bottom-row", type=float, default=479.0)

    p_row = sub.add_parser("row")
    p_row.add_argument("--fit", required=True, type=Path)
    p_row.add_argument("--v", required=True, type=float)

    args = ap.parse_args(argv)
    if args.cmd == "selftest":
        return selftest()

    if args.cmd == "fit":
        data = json.loads(args.points.read_text(encoding="utf-8"))
        xs = np.array([p["x_m"] for p in data["points"]], dtype=float)
        vs = np.array([p["v_px"] for p in data["points"]], dtype=float)
        fit = fit_tape(xs, vs)
        fit["nearest_visible_m"] = nearest_visible(fit, args.bottom_row)
        fit["bottom_row"] = args.bottom_row
        fit["source"] = str(args.points)
        args.out.write_text(json.dumps(fit, indent=2), encoding="utf-8")
        print(f"fit over X in [{fit['x_range_m'][0]:.2f}, {fit['x_range_m'][1]:.2f}] m")
        print(f"  rms {fit['rms_px']:.2f} px, max {fit['max_px']:.2f} px")
        print(f"  nearest visible floor point: {fit['nearest_visible_m']:.2f} m")
        print("  metres per pixel at the tape points:",
              ", ".join(f"{s*100:.1f}cm" for s in fit["metres_per_pixel"]))
        if fit["rms_px"] > 4.0:
            print("WARNING: residuals above 4 px - tape readings or camera mount suspect")
            return 2
        if fit["nearest_visible_m"] > 1.0:
            print("NOTE: floor contact is only measurable beyond "
                  f"{fit['nearest_visible_m']:.2f} m; a close stop needs another plane")
        return 0

    if args.cmd == "row":
        fit = json.loads(args.fit.read_text(encoding="utf-8"))
        print(f"row {args.v:.0f} -> {row_to_distance(fit, args.v):.3f} m")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
