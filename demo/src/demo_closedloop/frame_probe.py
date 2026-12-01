"""Explore a calibration frame: brightness, and where the strong horizontal edges are.

This is a diagnostic, not the runtime detector.  It exists to answer one
question before any detector is written: is the table's front edge a clean,
locatable horizontal line in this camera pose?  If yes, the runtime version can
be a few dozen lines; if no, the stop feature has to be chosen differently.

Usage: python frame_probe.py frames/calib_050.jpg [--rows 240 400] [--band 80 560]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def load_gray(path: Path) -> np.ndarray:
    img = Image.open(path).convert("L")
    return np.asarray(img, dtype=np.float32)


def row_profiles(gray: np.ndarray, band: tuple[int, int]) -> dict:
    x0, x1 = band
    patch = gray[:, x0:x1]
    # signed vertical gradient, averaged across the band
    grad = np.diff(patch, axis=0)
    mean_signed = grad.mean(axis=1)
    mean_abs = np.abs(grad).mean(axis=1)
    return {"signed": mean_signed, "abs": mean_abs, "band": (x0, x1)}


def column_profile(gray: np.ndarray, rows: tuple[int, int]) -> np.ndarray:
    y0, y1 = rows
    return np.abs(np.diff(gray[y0:y1, :], axis=1)).mean(axis=0)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--band", nargs=2, type=int, default=[80, 560])
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args(argv)

    gray = load_gray(args.image)
    h, w = gray.shape
    print(f"image {w}x{h}  mean {gray.mean():.1f}  std {gray.std():.1f}  "
          f"p5 {np.percentile(gray,5):.0f}  p95 {np.percentile(gray,95):.0f}")

    prof = row_profiles(gray, tuple(args.band))
    idx = np.argsort(prof["abs"])[::-1][: args.top * 3]
    # suppress neighbours within 6 rows so the list shows distinct edges
    picked: list[int] = []
    for i in idx:
        if all(abs(int(i) - p) > 6 for p in picked):
            picked.append(int(i))
        if len(picked) >= args.top:
            break

    print("\nstrongest horizontal edges (row, |grad|, signed grad):")
    for r in picked:
        print(f"  row {r:3d}  |g|={prof['abs'][r]:6.2f}  signed={prof['signed'][r]:+6.2f}")

    print("\nrow brightness every 20 rows (centre band average):")
    x0, x1 = args.band
    for y in range(0, h, 20):
        print(f"  y={y:3d}  {gray[y, x0:x1].mean():6.1f}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
