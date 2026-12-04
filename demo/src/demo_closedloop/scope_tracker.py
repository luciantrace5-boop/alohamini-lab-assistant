"""Local, real-time scope tracker (numpy only, no OpenCV, no network).

Why not the vision API
----------------------
The configured endpoint took ~35 s for one frame and its output schema moved
between calls.  It is fine for "is there a scope anywhere" but cannot sit inside
an approach loop.  This tracker is the in-loop component.

Why NCC and not segmentation
----------------------------
The oscilloscope sits directly in front of a bright wall, so a brightness
threshold merges panel and wall into one blob (measured: a 206x83 candidate for
a 121x63 target).  Normalised cross-correlation instead matches the panel's own
texture (screen, knobs, bezel) and is insensitive to additive lighting changes.
Scale is searched per frame because the target grows as the robot approaches.

Usage
-----
    python scope_tracker.py selftest
    python scope_tracker.py sequence frames/seq_162738 --init 269 158 390 221 \
        --model scope_range_model.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

TEMPLATE_W, TEMPLATE_H = 96, 48


# --------------------------------------------------------------------------
# NCC machinery
# --------------------------------------------------------------------------

def _ncc_map(win: np.ndarray, tpl: np.ndarray) -> np.ndarray:
    """Normalised cross-correlation of `tpl` over every valid position in `win`.

    Returns an array of shape (Hw-ht+1, Ww-wt+1).  Uses FFT for the numerator
    and integral images for the local mean/variance, so the cost is independent
    of the template size.
    """
    hw, ww = win.shape
    ht, wt = tpl.shape
    if hw < ht or ww < wt:
        raise ValueError("window smaller than template")

    t = tpl - tpl.mean()
    t_norm = float(np.sqrt((t * t).sum()))
    if t_norm < 1e-6:
        return np.zeros((hw - ht + 1, ww - wt + 1), dtype=np.float32)

    shape = (hw + ht - 1, ww + wt - 1)
    fw = np.fft.rfft2(win, s=shape)
    ft = np.fft.rfft2(t, s=shape)
    corr = np.fft.irfft2(fw * np.conj(ft), s=shape)
    corr = corr[: hw - ht + 1, : ww - wt + 1]

    # local sums of I and I^2 via integral images
    ii = np.zeros((hw + 1, ww + 1), dtype=np.float64)
    ii[1:, 1:] = np.cumsum(np.cumsum(win.astype(np.float64), axis=0), axis=1)
    ii2 = np.zeros((hw + 1, ww + 1), dtype=np.float64)
    ii2[1:, 1:] = np.cumsum(np.cumsum((win.astype(np.float64) ** 2), axis=0), axis=1)

    def box(ii_arr):
        return (ii_arr[ht:, wt:] - ii_arr[:-ht, wt:]
                - ii_arr[ht:, :-wt] + ii_arr[:-ht, :-wt])

    n = float(ht * wt)
    s1 = box(ii)
    s2 = box(ii2)
    var = np.maximum(s2 - s1 * s1 / n, 0.0)
    denom = np.sqrt(var) * t_norm
    # A near-flat window has a tiny denominator, and float32 FFT noise in the
    # numerator then produces "correlations" far above 1 (measured: 33.4 on
    # featureless background).  Require the window to have real structure
    # (std >= 2 grey levels) and clamp the result to the mathematical range.
    min_var = n * 4.0
    valid = (var > min_var) & (denom > 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        ncc = np.where(valid, corr / denom, 0.0)
    ncc = np.clip(ncc, -1.0, 1.0)
    return ncc.astype(np.float32)


def _resize(arr: np.ndarray, w: int, h: int) -> np.ndarray:
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return np.asarray(img.resize((max(2, w), max(2, h)), Image.BILINEAR), dtype=np.float32)


def _crop(gray: np.ndarray, box) -> np.ndarray | None:
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    H, W = gray.shape
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return gray[y0:y1, x0:x1]


def load_gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


def _grad(img: np.ndarray) -> np.ndarray:
    """Gradient magnitude.  Matching on this rather than raw intensity is what
    survives the exposure steps this camera produces (measured: a 63 grey-level
    jump mid-sequence, which broke the intensity template)."""
    gy, gx = np.gradient(img.astype(np.float32))
    return np.sqrt(gx * gx + gy * gy)


# --------------------------------------------------------------------------
# tracker
# --------------------------------------------------------------------------

class ScopeTracker:
    """Follow one instrument, reporting box, width and a confidence.

    The template is captured once and kept.  Updating it every frame lets the
    match slide onto a sub-structure that happens to look similar (measured: the
    box stayed 117 px wide for 1100 frames while the real instrument grew to
    262 px, because the template had drifted onto the knob cluster).  A fixed
    template plus a scale search keeps the whole instrument as the reference.
    """

    def __init__(self, box, min_conf: float = 0.45, smooth: float = 0.5) -> None:
        self.box = tuple(float(v) for v in box)
        self.ref_w = self.box[2] - self.box[0]
        self.ref_h = self.box[3] - self.box[1]
        self.ratio = 1.0
        self.min_conf = min_conf
        self.smooth = smooth
        self.template: np.ndarray | None = None
        self.lost = 0
        self.history: list[dict] = []

    # -- public ---------------------------------------------------------
    def init_template(self, gray: np.ndarray) -> bool:
        patch = _crop(gray, self.box)
        if patch is None:
            return False
        self.template = _resize(_grad(patch), TEMPLATE_W, TEMPLATE_H)
        return True

    def update(self, gray: np.ndarray, scale_spread: float = 0.04) -> dict:
        if self.template is None and not self.init_template(gray):
            return self._fail("no_template")

        feats = _grad(gray)

        # Scale search stays close to the running ratio: 1.6x of approach spread
        # over ~250 frames is 0.2% per frame, so +-4% is generous.  Widening it
        # lets the match jump to a lookalike structure (measured).
        #
        # BUT: after a coarse drive step of 0.25 m the apparent scale jumps by
        # 10-25%, far outside +-4%, so the tracker would declare "lost" and the
        # caller would pay a 5-20 s VLM re-anchor (measured 2026-12-03: 86 s for
        # 10 steps).  `scale_spread` lets the caller widen it for exactly one
        # frame after such a step; a wider spread is still one extra NCC sweep.
        spread = max(0.04, float(scale_spread))
        ratios = [self.ratio * (1.0 - spread + 2.0 * spread * i / 4.0) for i in range(5)]
        ratios = [r for r in ratios if r > 0.05]

        x0, y0, x1, y1 = self.box
        bw, bh = x1 - x0, y1 - y0
        margin = 0.28
        H, W = gray.shape

        wx0 = max(0, int(x0 - margin * bw))
        wy0 = max(0, int(y0 - margin * bh))
        wx1 = min(W, int(x1 + margin * bw))
        wy1 = min(H, int(y1 + margin * bh))
        win = feats[wy0:wy1, wx0:wx1]
        if win.shape[0] < 12 or win.shape[1] < 12:
            return self._fail("window_too_small")

        best = None
        for r in ratios:
            tw, th = int(round(self.ref_w * r)), int(round(self.ref_h * r))
            if tw < 12 or th < 8 or tw >= win.shape[1] or th >= win.shape[0]:
                continue
            tpl = _resize(self.template, tw, th)
            smap = _ncc_map(win, tpl)
            k = int(np.argmax(smap))
            iy, ix = divmod(k, smap.shape[1])
            score = float(smap[iy, ix])
            if best is None or score > best[0]:
                best = (score, wx0 + ix, wy0 + iy, tw, th, r)

        if best is None:
            return self._fail("no_scale_fits")

        score, bx, by, tw, th, ratio = best
        cand = (float(bx), float(by), float(bx + tw), float(by + th))
        if score < self.min_conf:
            return self._fail("low_conf", score, cand)

        a = self.smooth
        self.box = tuple((1 - a) * o + a * n for o, n in zip(self.box, cand))
        self.ratio = (1 - 0.3) * self.ratio + 0.3 * ratio
        self.lost = 0

        rec = {"found": True, "box": self.box, "conf": score, "ratio": self.ratio,
               "w": self.box[2] - self.box[0], "h": self.box[3] - self.box[1]}
        self.history.append(rec)
        return rec

    # -- internals ------------------------------------------------------
    def _fail(self, reason: str, score: float = 0.0, cand=None) -> dict:
        self.lost += 1
        rec = {"found": False, "reason": reason, "conf": float(score),
               "box": self.box, "w": self.box[2] - self.box[0],
               "h": self.box[3] - self.box[1]}
        if cand is not None:
            rec["candidate"] = cand
        self.history.append(rec)
        return rec


# --------------------------------------------------------------------------
# sequence evaluation
# --------------------------------------------------------------------------

def run_sequence(folder: Path, init_box, model: dict | None, stride: int = 1,
                 max_report: int = 30) -> int:
    files = sorted(folder.glob("*.jpg"))[::stride]
    if not files:
        raise SystemExit(f"no jpgs in {folder}")
    tracker = ScopeTracker(init_box)
    tracker.init_template(load_gray(files[0]))

    rows = []
    lost = 0
    for f in files:
        rec = tracker.update(load_gray(f))
        if not rec["found"]:
            lost += 1
        rows.append((f.stem, rec))

    every = max(1, len(rows) // max_report)
    print(f"{'frame':>6} {'w':>6} {'h':>6} {'conf':>6} {'ok':>3} {'dist_m':>7}  note")
    for i, (name, rec) in enumerate(rows):
        if i % every and i not in (0, len(rows) - 1):
            continue
        dist = ""
        if model:
            dist = f"{model['A_px_m'] / max(rec['w'], 1e-6) - model['setback_m']:7.3f}"
        print(f"{name:>6} {rec['w']:6.1f} {rec['h']:6.1f} {rec['conf']:6.2f} "
              f"{'y' if rec['found'] else 'n':>3} {dist}  {rec.get('reason','')}")

    widths = [r["w"] for _, r in rows]
    print(f"\nframes {len(rows)}  lost {lost} ({lost/len(rows)*100:.1f}%)  "
          f"width {widths[0]:.0f} -> {widths[-1]:.0f}  max {max(widths):.0f}")
    if model:
        d0 = model["A_px_m"] / widths[0] - model["setback_m"]
        d1 = model["A_px_m"] / widths[-1] - model["setback_m"]
        print(f"distance {d0:.2f} m -> {d1:.2f} m  (tape said 1.20 -> 0.70)")
    return 0


def selftest() -> int:
    checks = []

    # A structured "panel" (bezel + dark screen + knobs), not white noise: white
    # noise decorrelates as soon as it is resampled, which no real instrument does.
    tex = np.full((40, 80), 190.0, dtype=np.float32)
    tex[2:38, 2:78] = 150.0
    tex[6:26, 8:44] = 60.0          # screen
    tex[8:12, 20:40] = 210.0        # trace on the screen
    for kx in range(50, 76, 7):     # knobs
        tex[30:36, kx:kx + 5] = 90.0
    tex = _resize(tex, 80, 40)

    frame = np.full((480, 640), 150.0, dtype=np.float32)      # bright wall
    frame[200:240, 300:380] = tex
    t = ScopeTracker((300, 200, 380, 240))
    t.init_template(frame)
    checks.append(("ncc finds the patch in place", t.update(frame)["found"]))

    # grow the patch 2% per frame for 25 frames: 1.6x, matching the recorded
    # 1.20 m -> 0.70 m approach (the real rate is ~0.2% per frame at 25 fps)
    frame2 = np.full((480, 640), 150.0, dtype=np.float32)
    widths = []
    kept = True
    for step in range(1, 51):
        s = 1.01 ** step
        w, h = int(80 * s), int(40 * s)
        patch = _resize(tex, w, h)
        frame2[:] = 150.0
        cy, cx = 220, 340
        y0, x0 = cy - h // 2, cx - w // 2
        frame2[y0:y0 + h, x0:x0 + w] = patch
        r = t.update(frame2)
        kept = kept and r["found"]
        widths.append(r["w"])
    checks.append(("ncc follows a gradual approach", kept))
    checks.append(("width grows with approach", widths[-1] > widths[0] * 1.3))

    # a blank frame must be rejected, not coasted through
    r3 = t.update(np.full((480, 640), 150.0, dtype=np.float32))
    checks.append(("blank frame rejected", not r3["found"]))

    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    ok = all(c[1] for c in checks)
    print("selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")

    p_seq = sub.add_parser("sequence")
    p_seq.add_argument("folder", type=Path)
    p_seq.add_argument("--init", nargs=4, type=float, required=True,
                       metavar=("X0", "Y0", "X1", "Y1"))
    p_seq.add_argument("--model", type=Path)
    p_seq.add_argument("--stride", type=int, default=1)

    args = ap.parse_args(argv)
    if args.cmd == "selftest":
        return selftest()
    model = json.loads(args.model.read_text(encoding="utf-8")) if args.model else None
    return run_sequence(args.folder, tuple(args.init), model, args.stride)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
