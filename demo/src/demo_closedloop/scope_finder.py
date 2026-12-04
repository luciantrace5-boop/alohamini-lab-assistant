"""Specific-object finder: locate THE oscilloscope we calibrated, not "an
oscilloscope".

Why this exists
---------------
On 2026-12-04 the cloud VLM was the bottleneck and the main failure source:
  * 5-20 s per call, ~20-25% timeouts -> the robot stood still for minutes
  * it labelled other instruments as "oscilloscope" (conf 0.9) -> the robot
    drove at the wrong bench, once nearly hitting a table
  * its box size is inconsistent -> the width-based distance was off by 2x

This module replaces "is there an oscilloscope?" with "is OUR oscilloscope
visible, and how big is it?".  It matches a template cropped once from a good
frame, over the whole image, at many scales, using FFT normalised
cross-correlation on gradient magnitude (same features as scope_tracker, which
already survives the camera's exposure steps).

The matched SCALE is also the distance cue: width_px = ref_w * scale, and the
pinhole model w = A/(d+s) turns that into metres without relying on a box that
may or may not include the chassis.

No OpenCV, no torch: numpy + Pillow only, so it runs on the Pi as-is.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from scope_tracker import _crop, _grad, _ncc_map, _resize, load_gray


class Template:
    """A cropped appearance of one specific instrument."""

    def __init__(self, frame_gray: np.ndarray, box) -> None:
        patch = _crop(frame_gray, box)
        if patch is None:
            raise ValueError(f"template box too small: {box}")
        self.patch = _grad(patch)
        self.ref_w = float(patch.shape[1])
        self.ref_h = float(patch.shape[0])
        self.box = tuple(float(v) for v in box)

    @classmethod
    def from_file(cls, path: Path, box):
        return cls(load_gray(path), box)

    def save(self, path: Path) -> None:
        img = np.clip(self.patch, 0, 255).astype(np.uint8)
        Image.fromarray(img).save(path)

    def __repr__(self) -> str:
        return f"Template({self.ref_w:.0f}x{self.ref_h:.0f} from {self.box})"


def default_scales(max_scale: float = 3.0, n: int = 15, min_scale: float = 0.30):
    """Geometric scale ladder: small steps where the match is sensitive."""
    return [min_scale * (max_scale / min_scale) ** (i / (n - 1)) for i in range(n)]


def find(feats: np.ndarray, tpl: Template, scales=None, min_score: float = 0.30,
         max_candidates: int = 6):
    """Search the whole frame for the template.

    Returns a list of dicts sorted by score: {box, score, scale, w, h, cx, cy}.
    """
    if scales is None:
        scales = default_scales()
    H, W = feats.shape
    found = []
    for s in scales:
        tw = int(round(tpl.ref_w * s))
        th = int(round(tpl.ref_h * s))
        if tw < 16 or th < 12 or tw > W or th > H:
            continue
        t = _resize(tpl.patch, tw, th)
        if float(t.std()) < 1e-3:
            continue
        try:
            m = _ncc_map(feats, t)
        except ValueError:
            continue
        # take the best few peaks per scale so NMS has something to work with
        flat = m.ravel()
        k = min(3, flat.size)
        idx = np.argpartition(flat, -k)[-k:]
        for i in idx:
            score = float(flat[i])
            if score < min_score:
                continue
            iy, ix = divmod(int(i), m.shape[1])
            found.append({
                "box": (float(ix), float(iy), float(ix + tw), float(iy + th)),
                "score": score, "scale": float(s),
                "w": float(tw), "h": float(th),
                "cx": float(ix) + tw / 2.0, "cy": float(iy) + th / 2.0,
            })
    return _nms(found, max_candidates)


def _iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / ua if ua > 0 else 0.0


def _nms(cands, limit: int, iou_thr: float = 0.25):
    out = []
    for c in sorted(cands, key=lambda d: -d["score"]):
        if all(_iou(c["box"], o["box"]) < iou_thr for o in out):
            out.append(c)
        if len(out) >= limit:
            break
    return out


def best(feats: np.ndarray, tpl: Template, **kw):
    cands = find(feats, tpl, **kw)
    return cands[0] if cands else None


# --------------------------------------------------------------------------
# distance from matched scale (pinhole: w = A/(d+s))
# --------------------------------------------------------------------------

class RangeModel:
    """width_px -> metres for ONE instrument.  Fit from two known points."""

    def __init__(self, A: float, s: float) -> None:
        self.A = float(A)
        self.s = float(s)

    @classmethod
    def fit_two_points(cls, w1: float, d1: float, w2: float, d2: float):
        # w = A/(d+s)  =>  A = w1(d1+s) = w2(d2+s)
        if abs(w1 - w2) < 1e-6:
            raise ValueError("two points with the same width cannot be fitted")
        s = (w2 * d2 - w1 * d1) / (w1 - w2)
        A = w1 * (d1 + s)
        return cls(A, s)

    def distance(self, w: float | None) -> float | None:
        if w is None or w <= 1.0:
            return None
        return self.A / float(w) - self.s


# --------------------------------------------------------------------------
# selftest (synthetic: translate + rescale a real patch)
# --------------------------------------------------------------------------

def _synthetic_scene(patch: np.ndarray, scale: float, cx: int, cy: int,
                     W: int = 640, H: int = 480, noise: float = 3.0,
                     seed: int = 0):
    rng = np.random.default_rng(seed)
    frame = rng.normal(80, 18, (H, W)).astype(np.float32)
    # add some structured clutter so matching is not trivial
    for _ in range(12):
        x, y = rng.integers(0, W - 40), rng.integers(0, H - 40)
        w, h = rng.integers(20, 90), rng.integers(20, 90)
        frame[y:y + h, x:x + w] += rng.normal(30, 25)
    tw, th = max(8, int(patch.shape[1] * scale)), max(8, int(patch.shape[0] * scale))
    p = np.asarray(Image.fromarray(np.clip(patch, 0, 255).astype(np.uint8))
                   .resize((tw, th), Image.BILINEAR), dtype=np.float32)
    x0, y0 = int(cx - tw / 2), int(cy - th / 2)
    x0 = max(0, min(W - tw, x0))
    y0 = max(0, min(H - th, y0))
    frame[y0:y0 + th, x0:x0 + tw] = p + rng.normal(0, noise, (th, tw))
    return frame, (x0, y0, x0 + tw, y0 + th)


def selftest(frames_dir: Path | None = None) -> int:
    """Uses a real field frame when available, else a synthetic patch."""
    checks: list[tuple[str, bool]] = []
    frame_path = None
    if frames_dir is not None:
        cands = sorted(Path(frames_dir).glob("*.jpg"))
        if cands:
            frame_path = cands[min(4, len(cands) - 1)]

    if frame_path is not None:
        gray = load_gray(frame_path)
        # In rec-v9 shot_005 the oscilloscope sits around (278,128)-(372,228).
        tpl = Template(gray, (278, 128, 372, 228))
        checks.append(("template built", tpl.ref_w > 20 and tpl.ref_h > 20))

        for scale, cx, cy in ((0.7, 180, 300), (1.0, 320, 240), (1.6, 430, 200)):
            scene, true_box = _synthetic_scene(tpl.patch, scale, cx, cy)
            feats = _grad(scene)
            cands = find(feats, tpl, scales=default_scales(2.6, 13, 0.35))
            if not cands:
                checks.append((f"scale {scale}: found nothing", False))
                continue
            b = cands[0]
            tc = ((true_box[0] + true_box[2]) / 2, (true_box[1] + true_box[3]) / 2)
            err = math.hypot(b["cx"] - tc[0], b["cy"] - tc[1]) / max(1.0, true_box[2] - true_box[0])
            scale_err = abs(b["scale"] - scale) / scale
            checks.append((f"scale {scale:.1f}: centre err {err * 100:.0f}% "
                           f"scale err {scale_err * 100:.0f}% score {b['score']:.2f}",
                           err < 0.20 and scale_err < 0.15))
    else:
        # No field frames on this machine (e.g. the Pi): the synthetic fallback is
        # a random patch whose scale is genuinely ambiguous, so do not pretend to
        # measure accuracy.  The real validation runs from tools/validate_finder.py
        # against the recorded field sequences, which live on the dev workstation.
        print("  SKIP  scale accuracy (no field frames on this machine)")

    rm = RangeModel.fit_two_points(243.0, 0.60, 68.5, 2.32)
    checks.append((f"range model A={rm.A:.1f} s={rm.s:.3f}", 100 < rm.A < 220 and 0 < rm.s < 0.4))
    checks.append((f"range check: 243px -> {rm.distance(243.0):.2f} m",
                   abs(rm.distance(243.0) - 0.60) < 0.02))

    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    all_ok = all(c[1] for c in checks)
    print("selftest:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    import sys
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    sys.exit(selftest(d))

