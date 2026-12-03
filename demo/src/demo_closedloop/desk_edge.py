"""Desk-edge detection: estimate how far the robot's heading is from being
perpendicular to the desk.

Why this exists
---------------
On 2026-12-03 the robot drove forward while its heading was ~30 deg off the
desk.  The arms stick out sideways, so the RIGHT ARM hit the desk edge before the
chest reached it.  Centring the oscilloscope in the image does NOT guarantee a
perpendicular approach (the scope can sit off-centre on the desk).

Geometric idea: the desk's front edge is a straight line.  Seen from a camera
that is perpendicular to the desk, that line appears HORIZONTAL in the image.
When the robot is angled, the line is tilted.  So the tilt of the desk edge is a
direct measurement of the heading error.

Method (no OpenCV, works on the Pi with numpy+Pillow only):
  1. vertical-gradient magnitude  -> horizontal-ish edges stand out
  2. per column, take the strongest edge row inside a band -> point cloud
  3. robust line fit (RANSAC-lite) over those points -> slope -> tilt angle
"""

from __future__ import annotations

import math

import numpy as np


def to_gray(frame) -> np.ndarray:
    if frame.ndim == 2:
        return frame.astype(np.float32)
    return (0.299 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.114 * frame[:, :, 2]).astype(np.float32)


def vertical_edges(gray: np.ndarray) -> np.ndarray:
    g = np.zeros_like(gray)
    g[1:-1, :] = np.abs(gray[2:, :] - gray[:-2, :])
    return g


def edge_points(frame, row_lo: float = 0.40, row_hi: float = 0.95,
                col_lo: float = 0.10, col_hi: float = 0.90,
                min_grad: float = 25.0):
    """One strongest edge point per column inside the search band."""
    gray = to_gray(frame)
    mag = vertical_edges(gray)
    h, w = gray.shape
    y0, y1 = int(h * row_lo), int(h * row_hi)
    x0, x1 = int(w * col_lo), int(w * col_hi)
    pts = []
    for x in range(x0, x1):
        col = mag[y0:y1, x]
        if col.size == 0:
            continue
        idx = int(np.argmax(col))
        if col[idx] >= min_grad:
            pts.append((float(x), float(y0 + idx)))
    return pts


def fit_line_ransac(pts, iters: int = 300, tol: float = 2.0, seed: int = 0):
    """Fit y = a*x + b robustly; returns (a, b, inlier_count) or None."""
    if len(pts) < 20:
        return None
    P = np.array(pts, dtype=np.float64)
    rng = np.random.default_rng(seed)
    best = None
    n = len(P)
    for _ in range(iters):
        i, j = rng.integers(0, n, size=2)
        if i == j:
            continue
        x1, y1 = P[i]
        x2, y2 = P[j]
        if abs(x2 - x1) < 40:          # need a decent baseline for a stable slope
            continue
        a = (y2 - y1) / (x2 - x1)
        b = y1 - a * x1
        resid = np.abs(P[:, 1] - (a * P[:, 0] + b))
        inliers = int(np.sum(resid <= tol))
        if best is None or inliers > best[2]:
            best = (a, b, inliers)
    return best


def desk_edge_tilt(frame, **kw):
    """Return (tilt_deg, info).  tilt = angle of the desk edge vs horizontal.

    Positive tilt means the line goes DOWN to the right (image y grows downward)
    -> slope a > 0 -> tilt = -atan(a) in degrees with the usual math sense.
    Callers correct the heading by rotating until |tilt| is small, and the sign
    is validated empirically on hardware.
    """
    pts = edge_points(frame, **{k: v for k, v in kw.items()
                                if k in ("row_lo", "row_hi", "col_lo", "col_hi", "min_grad")})
    fit = fit_line_ransac(pts, seed=kw.get("seed", 0))
    if fit is None:
        return None, {"points": len(pts), "reason": "fit failed"}
    a, b, inl = fit
    tilt = -math.degrees(math.atan(a))
    return tilt, {"points": len(pts), "inliers": inl, "slope": a, "tilt_deg": tilt}


# --------------------------------------------------------------------------
# selftest
# --------------------------------------------------------------------------

def _synthetic_desk(tilt_deg: float, w: int = 640, h: int = 480,
                    edge_row: int = 330, near: int = 60, far: int = 170,
                    noise: float = 0.0, occlude: float = 0.0, seed: int = 0):
    frame = np.full((h, w), far, dtype=np.float32)
    t = math.tan(math.radians(tilt_deg))
    cx = w / 2.0
    rng = np.random.default_rng(seed)
    for x in range(w):
        row = int(edge_row - t * (x - cx))
        row = max(0, min(h - 1, row))
        frame[row:, x] = near
    if noise:
        frame += rng.normal(0, noise, frame.shape).astype(np.float32)
    if occlude:
        # a bright block covering part of the edge (e.g. the oscilloscope body)
        x0 = int(w * (0.35))
        frame[int(edge_row) - 90:int(edge_row) + 10, x0:x0 + int(w * occlude)] = far
    return frame


def selftest() -> int:
    checks: list[tuple[str, bool]] = []
    for tilt in (0.0, 3.0, -5.0, 10.0, -12.0):
        frame = _synthetic_desk(tilt)
        ang, info = desk_edge_tilt(frame)
        ok = ang is not None and abs(ang - tilt) < 1.5
        checks.append((f"clean tilt {tilt:+5.1f} -> {None if ang is None else round(ang, 2)}", ok))

    for tilt in (4.0, -7.0):
        frame = _synthetic_desk(tilt, noise=4.0, occlude=0.30, seed=1)
        ang, info = desk_edge_tilt(frame)
        ok = ang is not None and abs(ang - tilt) < 2.5
        checks.append((f"noisy+occluded tilt {tilt:+5.1f} -> {None if ang is None else round(ang, 2)}", ok))

    flat = np.full((480, 640), 128, dtype=np.float32)
    ang, info = desk_edge_tilt(flat)
    checks.append(("flat frame -> None", ang is None))

    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    all_ok = all(c[1] for c in checks)
    print("selftest:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    import sys
    sys.exit(selftest())
