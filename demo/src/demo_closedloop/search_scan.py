"""Search stage: in-place step turning + per-step settle/grab + pluggable detect.

T05 (D0 offline).  The robot turns in place through a fixed heading sequence
(eg. 8 x 45 deg), settles at every step, grabs a frame, and asks a *pluggable*
detector "is the oscilloscope here now?".  The first hit is returned as a
candidate (heading + pixel bbox); if the whole sweep comes back empty the result
is an explicit "not found" plus the list of headings that were tried.

Why the detector is an interface, not a call
--------------------------------------------
The real detector is the cloud VLM (`vlm_boxes.py`), which needs a vision key
that only exists on the Pi (`~/.config/alohamini/vision.env`).  On Windows we
have no key, so "detect" must be swappable:

  * `VlmDetector`          -- real VLM, runs on the Pi (network + key).
  * `TrackerStubDetector`  -- offline stub reusing `scope_tracker.py`: with a
                              known init bbox it answers "target present" per
                              frame (gradient NCC, no network).
  * `EmptyDetector`        -- always "not found"; models a sweep where the
                              target never enters view.

Both real and stub expose the same `detect(frame) -> Detection` contract, so the
search loop cannot tell them apart.

Why this module never moves the chassis
---------------------------------------
Turning is D3 hardware (`repos/vision/chassis_yaw.py`, needs a confirmed mapping
plus a live lekiwi host).  `run_scan` only *produces* the heading sequence and
records which headings were tried.  The physical turn + settle is injected as an
optional `on_turn(angle_deg)` callback; on the Pi that callback calls
`chassis_yaw`, offline it is a no-op.  No lock files, no ssh, no velocity.

Dependencies: numpy + Pillow only (Pi-safe; no torch/OpenCV).

Usage
-----
    python search_scan.py selftest
    python search_scan.py demo --frame ../data/sequences/seq_162738/0001.jpg \
        --init 272 161 389 216
"""

from __future__ import annotations

import argparse
import io
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
from PIL import Image

try:
    import scope_tracker  # local NCC tracker used by the offline stub
except ImportError:  # pragma: no cover - only when run from a foreign cwd
    scope_tracker = None

try:
    import vlm_boxes  # real cloud VLM (stdlib only); needs vision.env on the Pi
except ImportError:  # pragma: no cover
    vlm_boxes = None

Frame = np.ndarray
GrabFrame = Callable[[], Frame]
TurnHook = Callable[[float], None]


# --------------------------------------------------------------------------
# data model
# --------------------------------------------------------------------------

@dataclass
class Detection:
    """One detector answer.  `bbox` is pixel [x1, y1, x2, y2], top-left origin."""
    found: bool
    bbox: tuple[float, float, float, float] | None = None
    conf: float | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class Candidate:
    """A hit: the heading the robot was facing plus the box the detector returned."""
    angle_deg: float
    bbox: tuple[float, float, float, float]
    conf: float | None
    step_index: int
    meta: dict = field(default_factory=dict)


@dataclass
class ScanResult:
    """Either `found=True` with a candidate, or `found=False` with the headings
    that were swept before giving up."""
    found: bool
    candidate: Candidate | None = None
    scanned_angles: list[float] = field(default_factory=list)
    detections: list[Detection] = field(default_factory=list)


class Detector(Protocol):
    def detect(self, frame: Frame) -> Detection: ...


# --------------------------------------------------------------------------
# detector implementations
# --------------------------------------------------------------------------

class VlmDetector:
    """Real cloud detector.  Reuses `vlm_boxes.call_vision` (its prompt already
    asks for the oscilloscope) and re-normalises its 0-1000 bbox to pixels.

    Only usable where VISION_API_URL / VISION_API_KEY are present (the Pi)."""

    def __init__(self, timeout_s: float = 120.0) -> None:
        if vlm_boxes is None:
            raise RuntimeError("vlm_boxes is not importable (run from src/demo_closedloop)")
        self.timeout_s = timeout_s

    def detect(self, frame: Frame) -> Detection:
        import os

        vlm_boxes.load_env(Path.home() / ".config/alohamini/vision.env")
        if not os.environ.get("VISION_API_URL") or not os.environ.get("VISION_API_KEY"):
            raise RuntimeError(
                "VISION_API_URL / VISION_API_KEY not set; the real VLM only runs on "
                "the Pi (see ~/.config/alohamini/vision.env). Use a stub offline."
            )
        h, w = frame.shape[:2]
        out = vlm_boxes.call_vision(_to_jpeg(frame))
        # Endpoint is schema-unstable (D04): accept bbox / bbox_2d / box.
        box = out.get("bbox") or out.get("bbox_2d") or out.get("box")
        conf = out.get("confidence", out.get("conf"))
        if isinstance(box, (list, tuple)) and len(box) == 4:
            x1, y1, x2, y2 = (float(v) for v in box)
            px = (x1 * w / 1000.0, y1 * h / 1000.0, x2 * w / 1000.0, y2 * h / 1000.0)
            return Detection(True, bbox=px, conf=conf,
                             meta={"raw": out, "norm_bbox": list(box)})
        return Detection(False, conf=conf, meta={"raw": out})


class TrackerStubDetector:
    """Offline stub reusing `scope_tracker.ScopeTracker`.

    The template is captured once from the first frame the stub sees (the target
    is assumed to sit at `init_bbox` there, exactly how `run_sequence` seeds the
    tracker).  Each later `detect()` is a single tracker update, so a frame that
    still contains the target reports found, and a frame without it reports not
    found -- with no network and no key.
    """

    def __init__(self, init_bbox, min_conf: float = 0.45) -> None:
        if scope_tracker is None:
            raise RuntimeError("scope_tracker is not importable")
        self.tracker = scope_tracker.ScopeTracker(tuple(float(v) for v in init_bbox),
                                                  min_conf=min_conf)

    def detect(self, frame: Frame) -> Detection:
        gray = _to_gray(frame)
        if self.tracker.template is None and not self.tracker.init_template(gray):
            return Detection(False, meta={"reason": "init_crop_failed"})
        rec = self.tracker.update(gray)
        return Detection(rec["found"], bbox=tuple(rec["box"]), conf=rec["conf"],
                         meta={"reason": rec.get("reason"), "w": rec.get("w"),
                               "h": rec.get("h")})


class EmptyDetector:
    """Always 'not found'.  Models a sweep where the target never enters view."""

    def detect(self, frame: Frame) -> Detection:
        return Detection(False, conf=0.0, meta={"reason": "stub_empty"})


# --------------------------------------------------------------------------
# search loop
# --------------------------------------------------------------------------

def build_scan_angles(step_deg: float = 45.0, count: int = 8,
                      start_deg: float = 0.0) -> list[float]:
    """Cumulative absolute headings for an in-place sweep.

    8 x 45 deg -> [0, 45, 90, 135, 180, 225, 270, 315]: eight sectors, one full
    turn (the 315 -> 360 gap is the 360 == 0 wrap).
    """
    if count < 1:
        raise ValueError("count must be >= 1")
    return [start_deg + step_deg * i for i in range(count)]


def run_scan(angles: list[float], detector: Detector, grab_frame: GrabFrame,
             on_turn: TurnHook | None = None, verbose: bool = False) -> ScanResult:
    """Sweep `angles`, one detect per heading, first hit wins.

    `on_turn(angle_deg)` is called before grabbing at each step and stands for
    "issue the physical turn + settle" (chassis_yaw on the Pi).  Offline it is
    omitted, so no velocity is ever produced by this module.
    """
    scanned: list[float] = []
    detections: list[Detection] = []
    for i, ang in enumerate(angles):
        if on_turn is not None:
            on_turn(float(ang))
        frame = grab_frame()
        det = detector.detect(frame)
        scanned.append(float(ang))
        detections.append(det)
        if verbose:
            note = (f"box={tuple(round(v) for v in det.bbox)}"
                    if det.bbox else f"reason={det.meta.get('reason', '-')}")
            print(f"  step {i:>2}  heading {float(ang):+7.1f} deg  "
                  f"found={det.found}  conf={det.conf}  {note}")
        if det.found:
            assert det.bbox is not None
            cand = Candidate(float(ang), tuple(det.bbox), det.conf, i, det.meta)
            return ScanResult(True, candidate=cand, scanned_angles=scanned,
                              detections=detections)
    return ScanResult(False, candidate=None, scanned_angles=scanned,
                      detections=detections)


# --------------------------------------------------------------------------
# frame helpers
# --------------------------------------------------------------------------

def _load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _to_gray(frame: Frame) -> np.ndarray:
    if frame.ndim == 2:
        return frame.astype(np.float32)
    return np.asarray(Image.fromarray(frame).convert("L"), dtype=np.float32)


def _to_jpeg(frame: Frame, quality: int = 90) -> bytes:
    if frame.ndim == 2:
        arr = np.clip(frame, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr).convert("RGB")
    else:
        arr = frame if frame.dtype == np.uint8 else np.clip(frame, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def static_frame_source(path: Path) -> GrabFrame:
    """Grab the same frame every time (offline stand-in for the camera)."""
    frame = _load_rgb(path)
    return lambda: frame


# --------------------------------------------------------------------------
# selftest
# --------------------------------------------------------------------------

def _synthetic_panel_frame(w: int = 640, h: int = 480,
                           panel_box=(300, 200, 380, 240)) -> np.ndarray:
    """Bright wall + structured panel (bezel, dark screen, knobs).

    Shape borrowed from scope_tracker.selftest: white noise decorrelates on
    resample, so the panel has real structure the gradient NCC can lock onto.
    """
    frame = np.full((h, w, 3), 150, dtype=np.uint8)
    x0, y0, x1, y1 = panel_box
    frame[y0:y1, x0:x1] = 190                     # bezel
    frame[y0 + 6:y0 + 26, x0 + 8:x0 + 44] = 60    # screen
    frame[y0 + 8:y0 + 12, x0 + 20:x0 + 40] = 210  # trace on screen
    for kx in range(x0 + 50, x1 - 4, 7):          # knobs
        frame[y0 + 30:y0 + 36, kx:kx + 5] = 90
    return frame


class _IndexGatedDetector:
    """Selftest-only: found=False until the `hit_index`-th call, then a fixed box.

    run_scan asks once per heading, so the hit index maps 1:1 to the heading list
    (index 3 -> the 4th heading, 135 deg in the default 8x45 sweep)."""

    def __init__(self, hit_index: int, box=(10, 20, 30, 40)) -> None:
        self.hit_index = int(hit_index)
        self.box = tuple(float(v) for v in box)
        self._n = 0

    def detect(self, frame: Frame) -> Detection:
        self._n += 1
        return Detection(True, bbox=self.box, conf=0.99) if self._n > self.hit_index \
            else Detection(False, conf=0.0, meta={"reason": "gated"})


def selftest() -> int:
    checks: list[tuple[str, bool]] = []

    angles = build_scan_angles(45.0, 8)
    checks.append(("8x45 -> [0..315], 8 headings",
                   angles == [0, 45, 90, 135, 180, 225, 270, 315]))

    # path 1: a hit at the 4th heading -> candidate, and only 4 headings swept
    dummy = lambda: np.zeros((4, 4, 3), dtype=np.uint8)
    gate = _IndexGatedDetector(3)
    r1 = run_scan(angles, gate, dummy)
    checks.append(("hit path -> found=True", r1.found))
    checks.append(("hit heading recorded as 135 deg",
                   r1.candidate is not None and r1.candidate.angle_deg == 135.0))
    checks.append(("hit box passed through",
                   r1.candidate is not None and r1.candidate.bbox == (10.0, 20.0, 30.0, 40.0)))
    checks.append(("hit stops after 4 steps (no extra scan)",
                   r1.scanned_angles == [0, 45, 90, 135]))

    # path 2: nothing found anywhere -> explicit not-found + full heading list
    r2 = run_scan(angles, EmptyDetector(), dummy)
    checks.append(("miss path -> found=False", not r2.found))
    checks.append(("miss path reports all 8 swept headings",
                   r2.scanned_angles == angles))

    # stub backend itself: tracker stub finds the panel, then rejects a blank wall
    frame = _synthetic_panel_frame()
    stub = TrackerStubDetector((300, 200, 380, 240))
    d_hit = stub.detect(frame)
    checks.append(("TrackerStubDetector finds the panel in place", d_hit.found))
    blank = np.full((480, 640, 3), 150, dtype=np.uint8)
    d_blank = stub.detect(blank)
    checks.append(("TrackerStubDetector rejects a blank wall", not d_blank.found))

    # end-to-end stub path: first frame has the target -> hit on heading 0
    r3 = run_scan(angles, TrackerStubDetector((300, 200, 380, 240)),
                  lambda: frame)
    checks.append(("end-to-end stub hit at heading 0",
                   r3.found and r3.candidate is not None and r3.candidate.angle_deg == 0.0))

    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    ok = all(c[1] for c in checks)
    print("selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _fmt(res: ScanResult) -> str:
    if res.found and res.candidate:
        c = res.candidate
        return (f"FOUND  heading={c.angle_deg:+g} deg  conf={c.conf}  "
                f"bbox={tuple(round(v) for v in c.bbox)}  "
                f"step={c.step_index}  swept={len(res.scanned_angles)}")
    return f"NOT_FOUND  swept_headings={res.scanned_angles}"


def demo(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="offline search demo on one frame")
    ap.add_argument("--frame", type=Path, required=True)
    ap.add_argument("--init", nargs=4, type=float, required=True,
                    metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--step-deg", type=float, default=45.0)
    ap.add_argument("--count", type=int, default=8)
    args = ap.parse_args(argv)

    angles = build_scan_angles(args.step_deg, args.count)
    grab = static_frame_source(args.frame)
    print(f"frame {args.frame}  init bbox {tuple(args.init)}  "
          f"sweep {len(angles)} x {args.step_deg:g} deg = {angles}")

    print("\n[hit path] TrackerStubDetector (reuses scope_tracker, no network):")
    hit = run_scan(angles, TrackerStubDetector(tuple(args.init)), grab, verbose=True)
    print("  ->", _fmt(hit))

    print("\n[miss path] EmptyDetector (target never in view):")
    miss = run_scan(angles, EmptyDetector(), grab, verbose=True)
    print("  ->", _fmt(miss))
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    sub.add_parser("demo")
    args, rest = ap.parse_known_args(argv)
    if args.cmd == "selftest":
        return selftest()
    return demo(rest)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
