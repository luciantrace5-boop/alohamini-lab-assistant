"""Ground-plane calibration for AlohaMini table approach.

Why this exists
---------------
The demo needs exactly two quantities:

  1. bearing to the scope  (turn until it is centred)
  2. forward distance to the table's floor contact line  (stop before the edge)

Neither needs a depth sensor, a stereo pair, an arm-to-base extrinsic, or a map
pose.  A fixed, mechanically locked camera plus four surveyed floor points is
enough: those four correspondences define a homography between the image and
the floor plane, and every floor point in the image can then be read off in
metres.

Calibration procedure on site (10-15 min)
----------------------------------------
  * tape 4-6 marks on the floor in front of the robot, measure each mark's
    position in the robot frame: X = forward from the robot's origin, Y = left.
    Marks must not be collinear.
  * take one frame with the camera in its final, locked pose
  * read each mark's pixel position out of that frame
  * run:  python ground_calib.py solve --points survey.json --out ground_calib.json
  * the reported RMS residual is the honesty check.  Under 8 px is good.
    Over 20 px means a wrong measurement or the camera moved.

The resulting ground_calib.json is what table_guard.py consumes at run time.

Dependencies: numpy only (no OpenCV).  Tested with `python ground_calib.py selftest`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------
# homography
# --------------------------------------------------------------------------

def _normalise(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley normalisation: centre at the centroid, mean distance sqrt(2)."""
    centroid = points.mean(axis=0)
    shifted = points - centroid
    mean_dist = float(np.mean(np.linalg.norm(shifted, axis=1)))
    scale = math.sqrt(2.0) / mean_dist if mean_dist > 0 else 1.0
    T = np.array(
        [[scale, 0.0, -scale * centroid[0]],
         [0.0, scale, -scale * centroid[1]],
         [0.0, 0.0, 1.0]]
    )
    homog = np.hstack([points, np.ones((points.shape[0], 1))])
    return (homog @ T.T)[:, :2], T


def solve_homography_dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares homography mapping src -> dst (both Nx2), up to scale.

    src/dst must be normalised first; this keeps the DLT matrix conditioned.
    """
    if src.shape != dst.shape or src.shape[0] < 4:
        raise ValueError("need at least 4 corresponding point pairs")
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    A = np.asarray(rows, dtype=float)
    _, _, vt = np.linalg.svd(A)
    H = vt[-1].reshape(3, 3)
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def fit_homography(ground_xy: np.ndarray, pixel_uv: np.ndarray) -> dict:
    """ground (X forward, Y left, metres) -> pixel (u, v) homography + diagnostics."""
    if len(ground_xy) < 4:
        raise ValueError("need at least 4 surveyed points")
    g_src, Tg = _normalise(ground_xy.astype(float))
    p_dst, Tp = _normalise(pixel_uv.astype(float))
    Hn = solve_homography_dlt(g_src, p_dst)
    Tp_inv = np.linalg.inv(Tp)
    H = Tp_inv @ Hn @ Tg          # ground -> pixel, in original coordinates

    # residual check: project the survey ground points back into the image
    proj = apply_homography(H, ground_xy)
    residual_px = np.linalg.norm(proj - pixel_uv, axis=1)
    return {
        "H_ground_to_pixel": H.tolist(),
        "rms_px": float(np.sqrt(np.mean(residual_px ** 2))),
        "max_px": float(residual_px.max()),
        "per_point_px": residual_px.tolist(),
    }


def apply_homography(H: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    homog = np.hstack([np.asarray(pts_xy, float), np.ones((len(pts_xy), 1))])
    out = homog @ np.asarray(H).T
    denom = out[:, 2:3]
    if np.any(np.abs(denom) < 1e-12):
        raise ValueError("point mapped to infinity: not on the calibrated plane?")
    return out[:, :2] / denom


# --------------------------------------------------------------------------
# geometry recovered from the homography
# --------------------------------------------------------------------------

def horizon_line(H_ground_to_pixel: np.ndarray) -> np.ndarray:
    """Image line at infinity of the ground plane: l ~ H^-T [0,0,1]^T.

    Sanity check for a level camera: the line should be near horizontal and sit
    above the bottom of the image.  A sloped line means the camera is rolled.
    """
    H = np.asarray(H_ground_to_pixel, float)
    l = np.linalg.inv(H).T @ np.array([0.0, 0.0, 1.0])
    return l / np.linalg.norm(l[:2])


def horizon_row_at_centre(H_ground_to_pixel: np.ndarray, u: float) -> float:
    a, b, c = horizon_line(H_ground_to_pixel)
    if abs(b) < 1e-9:
        return float("nan")
    return float(-(a * u + c) / b)


def estimate_intrinsics(H_ground_to_pixel: np.ndarray, cx: float, cy: float) -> dict:
    """Estimate focal length from one ground homography (Zhang's constraints).

    With square pixels and a principal point assumed at (cx, cy), the two
    orthonormality constraints of the rotation columns over-determine a single
    unknown f, so we fit it in the least-squares sense.  This exists to get a
    bearing scale (radians per pixel) without hanging a chessboard.
    """
    H = np.asarray(H_ground_to_pixel, float)
    h1, h2 = H[:, 0], H[:, 1]

    def K_inv(f: float) -> np.ndarray:
        return np.array([[1.0 / f, 0.0, -cx / f],
                         [0.0, 1.0 / f, -cy / f],
                         [0.0, 0.0, 1.0]])

    # solve the two constraints as a linear problem in w = 1/f^2
    def residual(w: float) -> float:
        f = 1.0 / math.sqrt(w) if w > 0 else 1.0
        Ki = K_inv(f)
        a, b = Ki @ h1, Ki @ h2
        # r1.r2 = 0 ; |r1| = |r2|   (up to the same unknown scale, so use ratios)
        return (a @ b) ** 2 + (a @ a - b @ b) ** 2

    grid = np.linspace(1e-7, 1e-2, 4001)          # f from ~1000 down to ~10
    costs = np.array([residual(w) for w in grid])
    best = grid[int(np.argmin(costs))]
    f = 1.0 / math.sqrt(best)
    return {"fx_px": float(f), "cx": float(cx), "cy": float(cy),
            "residual": float(costs.min())}


# --------------------------------------------------------------------------
# survey file plumbing
# --------------------------------------------------------------------------

def load_survey(path: Path) -> tuple[np.ndarray, np.ndarray, float, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    pts = data["points"]
    if len(pts) < 4:
        raise SystemExit(f"{path}: needs >=4 points, found {len(pts)}")
    ground = np.array([p["ground"] for p in pts], dtype=float)
    pixel = np.array([p["pixel"] for p in pts], dtype=float)
    cx = float(data.get("cx", 320.0))
    cy = float(data.get("cy", 240.0))
    return ground, pixel, cx, cy


def build_calibration(survey_path: Path, out_path: Path) -> dict:
    ground, pixel, cx, cy = load_survey(survey_path)
    fit = fit_homography(ground, pixel)
    H = np.array(fit["H_ground_to_pixel"], float)
    intrinsics = estimate_intrinsics(H, cx, cy)
    horizon = horizon_line(H)
    calib = {
        "source_survey": str(survey_path),
        "cx": cx, "cy": cy,
        "H_ground_to_pixel": fit["H_ground_to_pixel"],
        "fit": {k: fit[k] for k in ("rms_px", "max_px", "per_point_px")},
        "intrinsics": intrinsics,
        "horizon_line": horizon.tolist(),
        "horizon_row_at_centre": horizon_row_at_centre(H, cx),
        "units": {"ground": "metres, X forward from robot origin, Y to the left",
                  "pixel": "pixels, origin top-left"},
        "point_count": int(len(ground)),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(calib, indent=2), encoding="utf-8")
    return calib


def pixel_to_ground(calib: dict, u: float, v: float) -> tuple[float, float]:
    H = np.array(calib["H_ground_to_pixel"], float)
    H_inv = np.linalg.inv(H)
    p = H_inv @ np.array([u, v, 1.0])
    p = p / p[2]
    return float(p[0]), float(p[1])


def pixel_to_bearing_deg(calib: dict, u: float, v: float) -> float:
    """Yaw of the ray through (u, v), degrees, positive to the left."""
    fx = calib["intrinsics"]["fx_px"]
    cx = calib["cx"]
    return float(math.degrees(math.atan2(cx - u, fx)))


# --------------------------------------------------------------------------
# synthetic self-test
# --------------------------------------------------------------------------

def _synthetic_homography(f=600.0, cx=320.0, cy=240.0,
                          height_m=0.38, pitch_down_deg=8.0, roll_deg=0.0):
    """Ground plane (Z=0) -> pixel for a camera at the origin looking forward.

    World frame: X forward, Y left, Z up.  The camera sits at (0, 0, height)
    and is pitched *down* about its own right axis (+X world at zero pitch is
    forward), so the ground appears below the image centre.
    """
    p = math.radians(pitch_down_deg)
    z_cam = np.array([math.cos(p), 0.0, -math.sin(p)])    # optical axis
    x_cam = np.array([0.0, -1.0, 0.0])                    # image right = world right
    y_cam = np.cross(z_cam, x_cam)                        # image down
    R_cam_to_world = np.column_stack([x_cam, y_cam, z_cam])

    if roll_deg:
        r = math.radians(roll_deg)
        roll = np.array([[math.cos(r), -math.sin(r), 0],
                         [math.sin(r), math.cos(r), 0],
                         [0, 0, 1]])
        R_cam_to_world = R_cam_to_world @ roll

    R = R_cam_to_world.T
    t_cam = -R @ np.array([0.0, 0.0, height_m])
    M = np.hstack([R[:, :2], t_cam.reshape(3, 1)])         # ground [X,Y,1] -> camera
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    return K @ M


def selftest() -> int:
    H_true = _synthetic_homography()
    ground = np.array([[0.40, -0.30], [0.40, 0.30], [0.70, -0.25],
                       [0.70, 0.25], [1.10, -0.20], [1.10, 0.20],
                       [1.60, 0.0], [0.90, 0.0]])
    pixel = apply_homography(H_true, ground)
    pixel += np.random.default_rng(7).normal(0.0, 0.6, pixel.shape)   # 0.6 px noise

    fit = fit_homography(ground, pixel)
    print(f"selftest: fit rms = {fit['rms_px']:.3f} px (noise sigma 0.6 px, "
          f"max {fit['max_px']:.3f})")

    calib = {"H_ground_to_pixel": fit["H_ground_to_pixel"], "cx": 320.0, "cy": 240.0,
             "intrinsics": estimate_intrinsics(np.array(fit["H_ground_to_pixel"]), 320.0, 240.0)}
    print(f"selftest: recovered fx = {calib['intrinsics']['fx_px']:.1f} px (true 600)")

    # forward distance recovery at the image centre column, a few metres out
    worst = 0.0
    for X in (0.45, 0.70, 1.00, 1.50):
        u, v = apply_homography(H_true, np.array([[X, 0.0]]))[0]
        Xu, Yu = pixel_to_ground(calib, u, v)
        err = abs(Xu - X)
        worst = max(worst, err)
        print(f"  X={X:.2f} m  pixel=({u:6.1f},{v:6.1f})  recovered X={Xu:.3f} Y={Yu:+.3f}  err={err*100:5.2f} cm")

    ok = fit["rms_px"] < 1.5 and abs(calib["intrinsics"]["fx_px"] - 600) / 600 < 0.15 and worst < 0.01
    print("selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest", help="run the synthetic recovery test")

    p_solve = sub.add_parser("solve", help="build calibration from a survey file")
    p_solve.add_argument("--points", required=True, type=Path)
    p_solve.add_argument("--out", required=True, type=Path)

    p_read = sub.add_parser("read", help="read a pixel out as ground metres + bearing")
    p_read.add_argument("--calib", required=True, type=Path)
    p_read.add_argument("--u", required=True, type=float)
    p_read.add_argument("--v", required=True, type=float)

    args = ap.parse_args(argv)
    if args.cmd == "selftest":
        return selftest()
    if args.cmd == "solve":
        calib = build_calibration(args.points, args.out)
        print(f"wrote {args.out}")
        print(f"RMS residual {calib['fit']['rms_px']:.2f} px over {calib['point_count']} points "
              f"(max {calib['fit']['max_px']:.2f})")
        print(f"estimated fx {calib['intrinsics']['fx_px']:.1f} px, horizon at row "
              f"{calib['horizon_row_at_centre']:.1f}")
        if calib["fit"]["rms_px"] > 20.0:
            print("WARNING: residual above 20 px - remeasure or re-check the camera did not move")
            return 2
        return 0
    if args.cmd == "read":
        calib = json.loads(args.calib.read_text(encoding="utf-8"))
        X, Y = pixel_to_ground(calib, args.u, args.v)
        print(f"ground forward X = {X:.3f} m, left Y = {Y:+.3f} m, "
              f"bearing = {pixel_to_bearing_deg(calib, args.u, args.v):+.1f} deg")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
