#!/usr/bin/env python3
"""End-to-end demo orchestrator: S1 search -> S2 align/approach -> S3 stop ->
S4 confirm -> S5 point, with S6 retry.

The point of this file is to make the whole demo **runnable before the demo
exists**.  Two environments implement the same small interface:

    SimEnv   -- a simulator: robot pose integrates, target sits at a known place,
                detection is geometric.  Deterministic, no hardware, no network.
    LiveEnv  -- real camera + real ZMQ chassis + cloud VLM (Pi only).

Because both implement the same `measure()` / `detect_scope()` / `turn_to()` /
`forward()` contract, the orchestration logic (stages, retry, timing, stop
criteria) is exercised by `rehearsal` and then reused unchanged on the real robot.

Stages mirror HANDOVER.md section 2:
    S1 search     : step turn, detect per heading, <= 90 s budget
    S2 approach   : cruise at <= 0.12 m/s while keeping the target centred
    S3 stop       : guard latches at stop_at_m (0.60 m), no contact
    S4 confirm    : VLM confidence >= 0.70 after stopping
    S5 point      : base aligned + pointer callback (arm is a later task)
    S6 retry      : whole sequence at most `max_attempts` times

Usage:
    python demo_sequence.py selftest
    python demo_sequence.py rehearsal --target-bearing 120 --target-dist 1.25
    python demo_sequence.py live --camera <by-id> --go     # hardware
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import approach_guard
import search_scan

DEFAULT_MODEL = Path(__file__).with_name("scope_range_model.json")
IMAGE_W = 640
IMAGE_H = 480
FOV_DEG = 60.0          # horizontal field of view of the chest camera (approx)
MAX_FORWARD_MPS = 0.12
MAX_TOTAL_S = 180.0     # whole demo budget (HANDOVER: <= 3 min)
# Smallest in-place turn worth issuing.  Below this the static friction makes the
# result unpredictable (a 5 deg pulse measured 0 or 8 deg), so corrections that
# small become a visible left-right wobble instead of a fix.
MIN_TURN_DEG = 10.0


# --------------------------------------------------------------------------
# config / result
# --------------------------------------------------------------------------

@dataclass
class DemoConfig:
    step_deg: float = 45.0
    count: int = 8
    stop_at_m: float = 0.60
    slow_at_m: float = 1.20
    cruise_mps: float = MAX_FORWARD_MPS
    align_tol_deg: float = 3.0      # S2: much tighter than 10 deg -- the arms stick
                                    # out sideways, so at a 30 deg heading error the
                                    # arm hits the desk before the chest does
                                    # (real contact, 2026-12-03)
    confirm_min_conf: float = 0.70  # S4
    max_attempts: int = 3           # S6
    max_total_s: float = MAX_TOTAL_S
    search_budget_s: float = 90.0   # S1
    settle_s: float = 0.5
    # Distance range our range model can actually serve.  Targets outside it are
    # recorded and skipped during the sweep (see stage_search).
    min_target_m: float = 0.70
    max_target_m: float = 5.00
    # Coarse-to-fine approach: at long range the VLM box under-covers the object
    # (measured 38 px at 3.0 m vs 54 px expected -> distance read 4.3 m instead of
    # 3.0 m), so absolute distance is unreliable far away.  Drive in fixed chunks
    # until we are close, then re-detect (accurate at <1.5 m) and do the fine
    # approach with the validated guard.
    coarse_threshold_m: float = 1.50
    coarse_chunk_m: float = 0.25   # small steps: a big chunk overshoots when the
                                   # far-range distance is biased (2026-12-03)
    # SAFETY: a single coarse round may not drive blindly further than this.  On
    # 2026-12-04 PM the robot drove 2.5 m on a drifting track and its arm brushed
    # a table; capping the round forces a re-detect much sooner.
    coarse_max_chunks: int = 4     # 4 x 0.25 m = 1.0 m per round
    # SAFETY (2026-12-03): autonomous far approach is OFF by default.  Two real
    # arm/desk contacts happened because (a) far distance is over-estimated ~1.4x
    # and (b) the coarse loop kept driving when the tracker lost the target.
    # Enable only with a clear aisle and a spotter.
    allow_far_approach: bool = False
    # Hard cap for autonomous approach when far approach is disabled.
    max_auto_approach_start_m: float = 2.00
    # Square-up: rotate until the desk edge is horizontal within this tolerance.
    square_tol_deg: float = 2.0
    square_probe_deg: float = 4.0
    # Visual servoing during the coarse phase: re-centre the target before each
    # small forward step.
    servo_tol_deg: float = 3.0
    # After squaring up to the desk, the scope may legitimately sit a few degrees
    # off-centre (it is not always centred on the desk), so use a wider window.
    post_square_bearing_deg: float = 15.0
    # Never drive if the desk-edge tilt is still worse than this (degrees).
    # Kept in line with MIN_TURN_DEG: we cannot reliably correct below that, so
    # driving up to it must be allowed (a 30 deg error caused the arm strike;
    # 10 deg is the working compromise).
    max_drive_tilt_deg: float = 10.0
    # Only square up against the desk edge when this close (metres).  Farther
    # away the edge cannot be read reliably and the attempt costs seconds.
    square_min_close_m: float = 1.60
    # Width-based stop (D19): when > 0, the approach stops once the tracked target
    # width reaches this many pixels.  Calibrate it by standing at the desired
    # standoff and measuring once.  This is more robust than the A/s distance model.
    stop_width_px: float = 0.0
    # Do not rotate while searching: detect in the current direction only.
    # Removes the "turned and locked onto another instrument" failure mode.
    no_search: bool = False
    min_speed_mps: float = 0.04


@dataclass
class StageLog:
    stage: str
    t: float
    detail: str = ""

    def as_dict(self) -> dict:
        return {"stage": self.stage, "t": round(self.t, 2), "detail": self.detail}


@dataclass
class DemoResult:
    success: bool
    attempts: int = 0
    final_distance_m: float | None = None
    final_bearing_deg: float | None = None
    pointed_bearing_deg: float | None = None
    confirm_conf: float | None = None
    width_stop_reached: bool = False
    elapsed_s: float = 0.0
    log: list[StageLog] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "success": self.success,
            "attempts": self.attempts,
            "final_distance_m": self.final_distance_m,
            "final_bearing_deg": self.final_bearing_deg,
            "pointed_bearing_deg": self.pointed_bearing_deg,
            "confirm_conf": self.confirm_conf,
            "width_stop_reached": self.width_stop_reached,
            "elapsed_s": round(self.elapsed_s, 2),
            "log": [s.as_dict() for s in self.log],
        }


# --------------------------------------------------------------------------
# environment interface helper
# --------------------------------------------------------------------------

def bearing_from_bbox(bbox, image_w: int = IMAGE_W, fov_deg: float = FOV_DEG) -> float:
    """Horizontal bearing of a box centre, in degrees, + = robot's left.

    Image x grows to the robot's RIGHT, so a box right of centre = negative
    bearing (= target is to the right, must turn clockwise).  Getting this sign
    wrong makes the robot turn away from the target.
    """
    if not bbox or len(bbox) != 4:
        return 0.0
    cx = (float(bbox[0]) + float(bbox[2])) / 2.0
    offset = (cx - image_w / 2.0) / (image_w / 2.0)   # -1 .. +1
    return -math.degrees(math.atan(offset * math.tan(math.radians(fov_deg / 2.0))))


# --------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------

def stage_search(env, cfg: DemoConfig, res: DemoResult) -> search_scan.Candidate | None:
    """S1: find a usable hit.

    Two modes:

    * ``no_search`` (default for the demo): look ONCE in the current direction,
      retrying detection up to 3 times, and never rotate.  This exists because
      the sweep is how the robot found the WRONG instrument on 2026-12-04: after
      a failed detection it turned and locked onto another device.  If the
      operator guarantees the instrument is in view, the sweep only adds risk.
    * sweep (``no_search=False``): the original N-heading scan.
    """
    t0 = env.now()
    if cfg.no_search:
        for attempt in range(1, 4):
            env.grab()
            _t0 = env.now()
            found, bbox, conf = env.detect_scope(fast=True)
            print(f"  [detect {attempt}/3] {env.now() - _t0:.1f}s found={found}", flush=True)
            if found and bbox is not None:
                width = float(bbox[2]) - float(bbox[0])
                dist = env.width_to_distance(width)
                res.log.append(StageLog("S1_search", env.now() - t0,
                                        f"HIT(no-search) dist={dist} conf={conf}"))
                return search_scan.Candidate(0.0, tuple(float(v) for v in bbox),
                                             conf, 0, {"distance_m": dist})
        res.log.append(StageLog("S1_search", env.now() - t0,
                                "no_search：3 次检测都没找到，不转向"))
        return None

    angles = search_scan.build_scan_angles(cfg.step_deg, cfg.count)
    heading = 0.0
    skipped: list[str] = []
    for idx, target in enumerate(angles):
        delta = float(target) - heading
        if abs(delta) > 0.5:
            print(f"  [search {idx + 1}/{len(angles)}] 转到 {target:+.0f}° ...", flush=True)
            env.turn_by(delta, settle_s=cfg.settle_s)
            heading = float(target)
        else:
            print(f"  [search {idx + 1}/{len(angles)}] 当前 {target:+.0f}° ...", flush=True)
        env.grab()
        _t0 = env.now()
        found, bbox, conf = env.detect_scope(fast=True)
        print(f"  [search {idx + 1}/{len(angles)}] 识别完成 {env.now() - _t0:.1f}s "
              f"found={found}", flush=True)
        if not found or bbox is None:
            continue
        width = float(bbox[2]) - float(bbox[0])
        dist = env.width_to_distance(width)
        if dist is None or (cfg.min_target_m <= dist <= cfg.max_target_m):
            res.log.append(StageLog(
                "S1_search", env.now() - t0,
                f"HIT heading={target:+.0f} deg dist={dist} conf={conf}"
                + (f" skipped={skipped}" if skipped else "")))
            return search_scan.Candidate(float(target), tuple(float(v) for v in bbox),
                                         conf, idx, {"distance_m": dist})
        # not usable: too far / too near for our range model -> keep sweeping
        skipped.append(f"h{target:+.0f}:{dist:.2f}m" if dist is not None else f"h{target:+.0f}:?")
        res.log.append(StageLog("S1_search", env.now() - t0,
                                f"skip heading={target:+.0f} dist={dist} (超出 "
                                f"{cfg.min_target_m}–{cfg.max_target_m} m)"))

    res.log.append(StageLog("S1_search", env.now() - t0,
                            f"NOT FOUND；skipped={skipped}"))
    return None


class _EnvDetector:
    """Adapts env.detect_scope() to the search_scan.Detector protocol."""

    def __init__(self, env) -> None:
        self.env = env

    def detect(self, frame) -> search_scan.Detection:
        found, bbox, conf = self.env.detect_scope()
        if not found:
            return search_scan.Detection(False, conf=conf, meta={"reason": "no scope"})
        return search_scan.Detection(True, bbox=bbox, conf=conf)


def stage_coarse_approach(env, cfg: DemoConfig, res: DemoResult) -> float | None:
    """Visual-servo the last several metres: each small step first re-centres the
    target, then drives a short distance.

    Why servoing instead of fixed chunks: on 2026-12-03 the robot drove 2.5 m on
    a fixed heading while the desk was ~30 deg off, and the right arm hit the desk.
    Re-centring every step keeps the approach aimed at the target instead of at
    whatever the initial heading pointed to.

    At long range the width-based distance is biased (~1.4x over-estimate at 3 m
    because the VLM box under-covers the object), so the absolute number is only
    used to decide "keep going", never for the final stop.
    """
    t0 = env.now()
    dist = None
    steps = 0
    misses = 0
    for _ in range(cfg.coarse_max_chunks):
        # Growth check is ON again, but with a loose ratio: a turn between steps
        # legitimately changes the apparent width (that false stop was 17%), while
        # a genuine drift shrinks it much more.  2026-12-04 PM: with the check
        # disabled the tracker drifted onto the background and the robot drove
        # 2.5 m until its left arm brushed a table edge -- which the robot cannot
        # feel at all (no tactile sensing, the camera looks at the target).
        width = env.measure_width(check_growth=True)
        if width is None:
            misses += 1
            if misses >= 2:
                res.log.append(StageLog("S2_coarse", env.now() - t0,
                                        "跟踪丢失，停止粗接近"))
                break
            continue
        misses = 0
        dist = env.width_to_distance(width)
        if dist is not None and dist <= cfg.coarse_threshold_m:
            break
        print(f"  [coarse {steps + 1}] 估计 {dist if dist is None else round(dist, 2)} m，"
              f"前进 {cfg.coarse_chunk_m * 100:.0f} cm ...", flush=True)
        # re-centre before each step (visual servoing)
        bearing = None
        if hasattr(env, "last_bearing"):
            bearing = env.last_bearing()
        if bearing is not None and abs(bearing) > cfg.servo_tol_deg:
            env.turn_by(bearing, settle_s=cfg.settle_s)
        drive = getattr(env, "drive_m", None)
        if not callable(drive):
            break
        drive(cfg.coarse_chunk_m)
        steps += 1
    # Re-detect at close range: the box is accurate here, so re-run the VLM and
    # restart the tracker from that box.  BUT every VLM call is a 10-25 s stall
    # that a human reads as "the robot froze" (measured 2026-12-04 PM: 104 s of
    # square-up, mostly one re-anchor).  Prefer the tracker, which has been
    # following the target all along; only fall back to the VLM if it has no
    # measurement.
    w_t = env.measure_width(check_growth=False)
    if w_t is not None:
        dist = env.width_to_distance(w_t)
        res.log.append(StageLog("S2_coarse", env.now() - t0,
                                f"steps={steps} 用跟踪器重测 dist≈{dist}（省一次 VLM）"))
        print(f"  [coarse] 用跟踪器重测 dist≈{dist}（省一次 VLM）", flush=True)
        return dist

    found, bbox, _conf = env.detect_scope()
    if found and bbox is not None:
        try:
            env.tracker = None          # force re-init from the fresh box
        except Exception:
            pass
        w = float(bbox[2]) - float(bbox[0])
        dist = env.width_to_distance(w)
        res.log.append(StageLog("S2_coarse", env.now() - t0,
                                f"steps={steps} re-detected dist={dist}"))
    else:
        res.log.append(StageLog("S2_coarse", env.now() - t0,
                                f"steps={steps} re-detect FAILED"))
    return dist


def stage_square_up(env, cfg: DemoConfig, res: DemoResult) -> float | None:
    """Rotate until the robot is perpendicular to the desk (desk edge horizontal).

    Why: on 2026-12-03 a ~30 deg heading error made the RIGHT ARM hit the desk
    before the chest, because the arms stick out sideways.  Centring the scope in
    the image is not enough -- the scope can sit off-centre on the desk.

    Both the sign and the gain are measured at runtime: nudge `probe_deg`, see how
    much the tilt changed, then correct proportionally.  No ground truth needed.
    """
    t0 = env.now()
    import desk_edge

    def measure():
        frame = env.grab()
        if frame is None:
            return None
        tilt, _info = desk_edge.desk_edge_tilt(frame)
        return tilt

    tilt = measure()
    if tilt is None:
        res.log.append(StageLog("S2_square", env.now() - t0, "看不到桌沿，跳过正对校正"))
        return None
    if abs(tilt) <= cfg.square_tol_deg:
        res.log.append(StageLog("S2_square", env.now() - t0, f"已正对（倾角 {tilt:+.1f}）"))
        return tilt

    # --- one probe to learn sign and gain ---------------------------------
    probe = cfg.square_probe_deg
    env.turn_by(probe, settle_s=cfg.settle_s)
    t2 = measure()
    gain = 1.0
    sign = 1.0
    if t2 is None:
        sign = -1.0                       # cannot see it after +probe -> try the other way
        env.turn_by(-probe, settle_s=cfg.settle_s)
    elif abs(t2) < abs(tilt):
        rate = (abs(tilt) - abs(t2)) / probe     # tilt degrees removed per turn degree
        gain = 1.0 / rate if rate > 0.2 else 1.0
        tilt = t2
    else:
        sign = -1.0
        env.turn_by(-probe, settle_s=cfg.settle_s)   # undo the bad probe
        tilt = measure()
    res.log.append(StageLog("S2_square", env.now() - t0,
                            f"试探 {probe:+.0f} deg -> 符号 {sign:+.0f} 增益 {gain:.2f}，倾角 {tilt}"))

    # --- proportional corrections -----------------------------------------
    for _ in range(3):
        if tilt is None:
            break
        if abs(tilt) <= cfg.square_tol_deg:
            break
        corr = sign * tilt * gain
        # Small in-place turns are swallowed by static friction (measured: a 5 deg
        # pulse can do 0 or 8 deg), so anything below MIN_TURN_DEG just turns into
        # a left-right wobble.  Accept the residual instead.
        if abs(corr) < MIN_TURN_DEG:
            res.log.append(StageLog("S2_square", env.now() - t0,
                                    f"修正量 {corr:+.1f}° < {MIN_TURN_DEG:.0f}°，不再微调"))
            break
        env.turn_by(corr, settle_s=cfg.settle_s)
        tilt = measure()
        res.log.append(StageLog("S2_square", env.now() - t0, f"修正后倾角 {tilt}"))
    return tilt


def stage_align(env, cfg: DemoConfig, bearing_deg: float, res: DemoResult) -> None:
    """S2 part 1: turn so the target sits inside the centre +-align_tol window."""
    t0 = env.now()
    env.turn_by(bearing_deg, settle_s=cfg.settle_s)
    res.log.append(StageLog("S2_align", env.now() - t0, f"turned {bearing_deg:+.1f}"))


def stage_approach(env, cfg: DemoConfig, res: DemoResult) -> float | None:
    """S2+S3: drive forward until the guard latches; return the distance at stop."""
    t0 = env.now()
    guard = approach_guard.ApproachGuard(
        approach_guard.GuardConfig(
            stop_at_m=cfg.stop_at_m,
            slow_at_m=max(cfg.slow_at_m, cfg.stop_at_m + 0.2),
            cruise_speed_mps=cfg.cruise_mps,
        )
    )
    dist = None
    steps = 0
    while env.now() - t0 < 60.0:
        width = env.measure_width()
        dist = env.width_to_distance(width)
        speed = guard.update(dist, now_s=env.now(), measured_at_s=env.now())
        env.forward(speed)
        steps += 1
        if steps > 4 and speed == 0.0:
            break
        env.tick()
    res.log.append(StageLog("S2_approach", env.now() - t0,
                            f"steps={steps} stop_dist={dist}"))
    return dist


def stage_approach_width(env, cfg: DemoConfig, res: DemoResult) -> float | None:
    """S2+S3 with a WIDTH-based stop criterion (DECISIONS D19).

    Why not distance: the `w = A/(d+s)` model is calibrated per oscilloscope and
    the VLM box width is not even monotonic at range (80 px measured at both
    0.9 m and 1.2 m on 2026-12-03).  So the final stop uses only "does the target
    look as big as it did when we stood at the desired standoff", which is one
    measurement per scope and independent of the A/s fit.

    Each step still re-centres the target (visual servoing) before driving a
    short distance, so the approach stays aimed at the target.
    """
    t0 = env.now()
    W = float(cfg.stop_width_px)
    steps = 0
    misses = 0
    reanchors = 0
    last_w = None
    while env.now() - t0 < 90.0 and steps < 4000:
        w = env.measure_width(0.15)
        if w is None:
            misses += 1
            if misses >= 3:
                # SAFETY (2026-12-04 PM): do NOT re-anchor here.  Re-initialising
                # the tracker mid-approach resets the width to a new scale, the
                # controller then believes the target is far and drives at cruise
                # -- measured: the robot charged forward and a human had to shove
                # it sideways to avoid hitting a table.  Losing the track now means
                # STOP, even though it may end the run short.
                res.log.append(StageLog("S2_approach", env.now() - t0,
                                        "跟踪丢失，停止（不再重锚定）"))
                print("  [safety] 跟踪丢失 -> 停车（不重锚定）", flush=True)
                break
            env.tick()
            continue
        misses = 0
        last_w = float(w)
        if last_w >= W:
            res.width_stop_reached = True
            res.log.append(StageLog("S2_approach", env.now() - t0,
                                    f"宽度 {last_w:.0f} >= W_stop {W:.0f}，停车"))
            break
        bearing = None
        if hasattr(env, "last_bearing"):
            bearing = env.last_bearing()
        # NOTE: do NOT re-centre on the scope here.  The robot has just been
        # squared up to the DESK edge; turning toward the scope would undo that
        # and make it approach diagonally, putting one arm near the table
        # (observed 2026-12-04).  Only correct gross drift, to keep the target
        # in frame.
        if bearing is not None and abs(bearing) > max(15.0, cfg.servo_tol_deg):
            env.turn_by(bearing, settle_s=cfg.settle_s)
        ratio = last_w / W if W > 0 else 1.0
        if steps % 5 == 0:
            print(f"  [approach] 宽度 {last_w:.0f}/{W:.0f} px ({ratio * 100:.0f}%) "
                  f"steps={steps}", flush=True)
        if ratio < 0.75:
            v = cfg.cruise_mps
        else:
            # last quarter: ramp down linearly to the minimum speed
            v = max(cfg.min_speed_mps, cfg.cruise_mps * (1.0 - ratio) / 0.25)
        env.forward(v)
        steps += 1
        env.tick()
    env.forward(0.0)
    for _ in range(10):
        env.forward(0.0)
        env.tick()
    dist = env.width_to_distance(last_w)
    res.log.append(StageLog("S2_approach", env.now() - t0,
                            f"steps={steps} stop_width={last_w} dist≈{dist}"))
    return dist


def stage_confirm(env, cfg: DemoConfig, res: DemoResult) -> bool:
    """S4: after stopping, ask the detector again and require confidence.

    The cloud VLM often returns `found: true` **without** a confidence field
    (observed repeatedly on 2026-12-01/02).  Treating a missing confidence as a
    failure made a physically perfect stop report as failed, so: a missing
    confidence is accepted (the presence of a box IS the signal), but logged.
    """
    t0 = env.now()
    found, bbox, conf = env.detect_scope()
    if not found:
        ok = False
        detail = "not found"
    elif conf is None:
        ok = True
        detail = f"found, no confidence reported (accepted); bbox={bbox}"
    else:
        ok = conf >= cfg.confirm_min_conf
        detail = f"conf={conf:.2f}"
    res.log.append(StageLog("S4_confirm", env.now() - t0, f"{detail} ok={ok}"))
    res.confirm_conf = conf
    return ok


def stage_point(env, cfg: DemoConfig, bearing_deg: float | None, res: DemoResult) -> None:
    """S5: point at the target.  The arm itself is a later task; here the base
    is aligned and a pointer callback records the commanded bearing.

    `bearing_deg` may be None when the tracker supplied the final measurement and
    the bearing was unavailable; treat that as "already centred" (0 deg).
    """
    t0 = env.now()
    if bearing_deg is None:
        bearing_deg = 0.0
    env.point(bearing_deg)
    res.pointed_bearing_deg = bearing_deg
    res.log.append(StageLog("S5_point", env.now() - t0, f"bearing={bearing_deg:+.1f}"))


# --------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------

def run_demo(env, cfg: DemoConfig | None = None) -> DemoResult:
    cfg = cfg or DemoConfig()
    res = DemoResult(success=False)
    t_start = env.now()
    for attempt in range(1, cfg.max_attempts + 1):
        res.attempts = attempt
        res.log.append(StageLog(f"attempt_{attempt}", env.now() - t_start))

        cand = stage_search(env, cfg, res)
        if cand is None:
            continue

        bearing = bearing_from_bbox(cand.bbox)
        stage_align(env, cfg, bearing, res)

        bbox2 = cand.bbox
        # Refresh the tracker on the NEW frame before reading its bearing: after
        # turn_by() the cached bearing is from before the turn, and using it
        # triggered a second (wrong) realign and burned every attempt
        # (bug found on hardware 2026-12-04).  measure_width() is a few ms.
        try:
            env.measure_width()
        except Exception:
            pass
        try:
            residual = env.last_bearing()
        except Exception:
            residual = None
        if residual is None:
            residual = 0.0
        print(f"  [align] 已对准，残余 {residual:+.1f}°（跟踪器，省一次 VLM）", flush=True)
        if abs(residual) > max(cfg.align_tol_deg, MIN_TURN_DEG):
            stage_align(env, cfg, residual, res)
            try:
                env.measure_width()
                residual = env.last_bearing() or 0.0
            except Exception:
                residual = 0.0
        if abs(residual) > cfg.align_tol_deg:
            res.log.append(StageLog("S2_align", env.now() - t_start,
                                    f"方位仍偏 {residual:+.1f} deg > {cfg.align_tol_deg:.0f}，不前进"))
            continue

        # SAFETY: only drive if the detected target is at a plausible distance.
        # A box that is already very close (or absurdly far) means the detector
        # latched onto the wrong object -- e.g. something on the neighbouring
        # desk, which is how the robot collided on 2026-12-02.  In that case do
        # NOT move; retry instead.
        d0 = None
        if bbox2 is not None:
            d0 = env.width_to_distance(float(bbox2[2]) - float(bbox2[0]))

        # Far target: visual-servo closer in small steps (re-centring the target
        # each step), then re-detect at close range.  DISABLED by default.
        if d0 is not None and d0 > cfg.coarse_threshold_m:
            if not cfg.allow_far_approach:
                res.log.append(StageLog(
                    "S2_align", env.now() - t_start,
                    f"目标 {d0:.2f} m 超出自动接近范围，远距离接近已禁用，不前进"))
                continue
            d0 = stage_coarse_approach(env, cfg, res)
            foundN, bboxN, _cN = env.detect_scope()
            if not foundN or bboxN is None:
                res.log.append(StageLog("S2_coarse", env.now() - t_start,
                                        "粗接近后看不到目标，不前进"))
                continue
            residual = bearing_from_bbox(bboxN)
            if abs(residual) > cfg.align_tol_deg:
                stage_align(env, cfg, residual, res)
                foundN, bboxN, _cN = env.detect_scope()
                residual = bearing_from_bbox(bboxN) if foundN else 999.0
            if not foundN or bboxN is None or abs(residual) > cfg.align_tol_deg:
                res.log.append(StageLog("S2_coarse", env.now() - t_start,
                                        f"粗接近后方位仍偏 {residual:+.1f}，不前进"))
                continue
            bbox2 = bboxN
            d0 = env.width_to_distance(float(bboxN[2]) - float(bboxN[0]))

        # Square up against the desk edge NOW (only meaningful at close range,
        # where the desk edge dominates the lower image).  With the arms sticking
        # out sideways, a few degrees of heading error becomes an arm strike.
        # At 2+ m the desk edge is too far to read reliably AND a failed tracker
        # measurement here falls back to a VLM call: measured 2026-12-04 PM, that
        # cost 18 s of the 82 s run for nothing.  Skip it while still far; the
        # approach re-checks the target every frame anyway.
        _d_sq = None
        try:
            _w_sq = env.measure_width(check_growth=False)
            _d_sq = env.width_to_distance(_w_sq)
        except Exception:
            _d_sq = None
        if _d_sq is not None and _d_sq > cfg.square_min_close_m:
            res.log.append(StageLog("S2_square", env.now() - t_start,
                                    f"距离 {_d_sq:.2f} m 仍较远，跳过正对校正（省时）"))
            print(f"  [square] 距离 {_d_sq:.2f} m 仍较远，跳过正对校正", flush=True)
            tilt = None
        else:
            tilt = stage_square_up(env, cfg, res)
        # If squaring could not get us near-perpendicular, do NOT drive: an 8+ deg
        # heading error is what put the right arm into a desk on 2026-12-03.
        if tilt is not None and abs(tilt) > cfg.max_drive_tilt_deg:
            res.log.append(StageLog("S2_square", env.now() - t_start,
                                    f"倾角仍 {tilt:+.1f} > {cfg.max_drive_tilt_deg:.0f}，不前进"))
            continue
        # Prefer the tracker here (instant) over another 5-20 s VLM call: it has
        # been following the target through the whole approach, and every extra
        # VLM call is time the robot appears "stuck" to a human watcher
        # (measured 2026-12-04: 7 minutes of apparent inaction, almost all VLM).
        if _d_sq is not None and tilt is None:
            # square-up was skipped because we are still far: reuse the
            # measurement instead of grabbing the same frame again.
            d0 = _d_sq
            residual = env.last_bearing() if hasattr(env, "last_bearing") else None
            print(f"  [square] 复用测量 dist≈{d0}（跳过正对，省一次测量）", flush=True)
        else:
            w_t = env.measure_width(check_growth=False)
            d0 = env.width_to_distance(w_t)
            residual = env.last_bearing() if hasattr(env, "last_bearing") else None
            if d0 is None:
                foundS, bboxS, _confS = env.detect_scope()
                if foundS and bboxS is not None:
                    bbox2 = bboxS
                    residual = bearing_from_bbox(bboxS)
                    d0 = env.width_to_distance(float(bboxS[2]) - float(bboxS[0]))
                res.log.append(StageLog("S2_square", env.now() - t_start,
                                        f"跟踪器无测量，改用 VLM（dist={d0}）"))
            else:
                res.log.append(StageLog("S2_square", env.now() - t_start,
                                        f"用跟踪器测量 dist≈{d0}（省一次 VLM）"))
        print(f"  [square] 测量完成 dist≈{d0}  剩余倾角 {tilt}", flush=True)
        # Being square to the desk wins over "scope perfectly centred": if the
        # scope sits off-centre on the desk, squaring leaves a few degrees of
        # bearing by definition, so allow a wider window here.
        if residual is not None and abs(residual) > cfg.post_square_bearing_deg:
            res.log.append(StageLog("S2_square", env.now() - t_start,
                                    f"正对校正后方位偏 {residual:+.1f} > "
                                    f"{cfg.post_square_bearing_deg:.0f}，不前进"))
            continue
        if d0 is None:
            res.log.append(StageLog("S2_square", env.now() - t_start,
                                    "既没有框也没有跟踪宽度，不前进"))
            continue

        upper = cfg.max_target_m if cfg.allow_far_approach else cfg.max_auto_approach_start_m
        if d0 is not None and not (cfg.stop_at_m + 0.10 <= d0 <= upper):
            res.log.append(StageLog(
                "S2_align", env.now() - t_start,
                f"目标距离 {d0:.2f} m 不合理（应在 {cfg.stop_at_m + 0.10:.2f}–{upper:.2f}），不前进"))
            continue

        if cfg.stop_width_px > 0:
            dist = stage_approach_width(env, cfg, res)
        else:
            dist = stage_approach(env, cfg, res)
        res.final_distance_m = dist

        if not stage_confirm(env, cfg, res):
            res.log.append(StageLog("S6_retry", env.now() - t_start, "confirm failed"))
            continue

        stage_point(env, cfg, residual, res)
        res.final_bearing_deg = residual
        # Success uses the post-square window: after squaring to the desk the
        # scope legitimately sits a few degrees off-centre (it is not always
        # centred on the desk).  Using align_tol here flagged a perfectly good
        # approach as failed on 2026-12-03.
        bearing_ok = (residual is None or abs(residual) <= cfg.post_square_bearing_deg)
        if cfg.stop_width_px > 0:
            stopped_ok = res.width_stop_reached
        else:
            stopped_ok = dist is not None and dist >= cfg.stop_at_m - 0.05
        res.success = bool(bearing_ok and stopped_ok)
        res.elapsed_s = env.now() - t_start
        res.log.append(StageLog("done", res.elapsed_s, f"success={res.success}"))
        return res

    res.elapsed_s = env.now() - t_start
    res.log.append(StageLog("give_up", res.elapsed_s, f"attempts={res.attempts}"))
    return res


# --------------------------------------------------------------------------
# simulator
# --------------------------------------------------------------------------

class SimEnv:
    """Deterministic simulator: pose integrates, target at a fixed world point.

    The robot starts at the origin facing +x; the target is placed at
    (target_dist * cos(b), target_dist * sin(b)) where b = --target-bearing.
    Bearing b > 0 means the target is to the robot's left, matching theta.vel +.
    """

    def __init__(self, target_bearing_deg: float = 120.0, target_dist_m: float = 1.25,
                 model: dict | None = None, t0: float = 0.0) -> None:
        b = math.radians(target_bearing_deg)
        self.target = (target_dist_m * math.cos(b), target_dist_m * math.sin(b))
        self.x = 0.0
        self.y = 0.0
        self.heading = 0.0          # deg, + = left/CCW
        self.model = model or {"A_px_m": 171.24, "setback_m": 0.178}
        self.t = t0
        self.pointed = None
        self.forward_mps = 0.0
        self.history: list[dict] = []

    # -- clock -----------------------------------------------------------
    def now(self) -> float:
        return self.t

    def tick(self, dt: float = 0.1) -> None:
        self.t += dt
        if self.forward_mps:
            v = max(-MAX_FORWARD_MPS, min(MAX_FORWARD_MPS, self.forward_mps))
            hr = math.radians(self.heading)
            # theta + = CCW = robot's left => +y in this world frame.
            # NOTE: must multiply by dt - forgetting it makes the robot travel
            # 10x too far per tick and the stop distance meaningless.
            self.x += v * dt * math.cos(hr)
            self.y += v * dt * math.sin(hr)
        self.history.append({"t": round(self.t, 2), "x": round(self.x, 3),
                             "y": round(self.y, 3), "h": round(self.heading, 1),
                             "v": round(self.forward_mps, 3)})

    # -- geometry --------------------------------------------------------
    def _target_bearing(self) -> float:
        dx = self.target[0] - self.x
        dy = self.target[1] - self.y
        world = math.degrees(math.atan2(dy, dx))
        return (world - self.heading + 180.0) % 360.0 - 180.0

    def _target_distance(self) -> float:
        return math.hypot(self.target[0] - self.x, self.target[1] - self.y)

    def measure_width(self, min_spread: float = 0.04, check_growth: bool = True) -> float | None:
        """Apparent width in pixels, or None when the target is not in view."""
        if abs(self._target_bearing()) > FOV_DEG / 2.0:
            return None
        d = self._target_distance()
        return self.model["A_px_m"] / (d + self.model["setback_m"])

    def width_to_distance(self, width_px):
        if width_px is None or width_px <= 1.0:
            return None
        return self.model["A_px_m"] / width_px - self.model["setback_m"]

    def grab(self):
        """Render the scene so the desk edge tilts with the heading error.

        When the robot faces the target, the desk is perpendicular and its edge
        is horizontal (tilt 0).  This lets the rehearsal exercise the square-up
        stage without hardware.
        """
        b = self._target_bearing()
        h, w = IMAGE_H, IMAGE_W
        frame = np.full((h, w), 150, dtype=np.float32)
        t = math.tan(math.radians(-b))          # edge slope for bearing error b
        cx = w / 2.0
        base = int(h * 0.62)
        for x in range(w):
            row = int(base + t * (x - cx))
            row = max(0, min(h - 1, row))
            frame[row:, x] = 60
        # add a bright panel where the target is, so the frame is not featureless
        wr = self.measure_width()
        if wr is not None:
            cx_t = IMAGE_W / 2.0 - math.tan(math.radians(b)) / math.tan(math.radians(FOV_DEG / 2.0)) * (IMAGE_W / 2.0)
            cx_t = float(np.clip(cx_t, 0, IMAGE_W - 1))
            half = max(2, int(wr / 2))
            x0, x1 = int(max(0, cx_t - half)), int(min(IMAGE_W, cx_t + half))
            frame[IMAGE_H // 2 - 30:IMAGE_H // 2 + 30, x0:x1] = 220
        return frame

    def detect_scope(self, fast: bool = False):
        """Geometric detection: visible within the FOV, confidence from distance."""
        b = self._target_bearing()
        if abs(b) > FOV_DEG / 2.0:
            return False, None, 0.0
        w = self.measure_width()
        if w is None:
            return False, None, 0.0
        cx = IMAGE_W / 2.0 - math.tan(math.radians(b)) / math.tan(math.radians(FOV_DEG / 2.0)) * (IMAGE_W / 2.0)
        cx = float(np.clip(cx, 0, IMAGE_W - 1))
        half = max(2.0, w / 2)
        d = self._target_distance()
        conf = 0.95 if d < 1.6 else 0.6
        return True, (cx - half, IMAGE_H / 2 - 30, cx + half, IMAGE_H / 2 + 30), conf

    # -- actuation -------------------------------------------------------
    def turn_by(self, delta_deg: float, settle_s: float = 0.0) -> float:
        """Turn in place by a relative delta (deg, + = left/CCW)."""
        delta = float(delta_deg)
        if abs(delta) < 0.5:
            return self.heading
        rate = 20.0  # deg/s, matches the live default
        steps = max(1, int(abs(delta) / rate / 0.1))
        for _ in range(steps):
            self.heading += math.copysign(rate * 0.1, delta)
            self.tick(0.1)
        if settle_s:
            end = self.t + settle_s
            while self.t < end:
                self.tick(0.1)
        return self.heading

    # backwards-compatible alias used by older call sites
    def turn_to(self, target_delta_deg: float, settle_s: float = 0.0) -> float:
        return self.turn_by(target_delta_deg, settle_s)

    def forward(self, speed_mps: float) -> None:
        self.forward_mps = float(speed_mps)

    def point(self, bearing_deg: float) -> None:
        self.pointed = float(bearing_deg)


# --------------------------------------------------------------------------
# modes
# --------------------------------------------------------------------------

def load_model(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mode_rehearsal(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="rehearsal")
    ap.add_argument("--target-bearing", type=float, default=120.0)
    ap.add_argument("--target-dist", type=float, default=1.25)
    ap.add_argument("--stop-at", type=float, default=0.60)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    model = load_model(DEFAULT_MODEL)
    env = SimEnv(args.target_bearing, args.target_dist, model)
    cfg = DemoConfig(stop_at_m=args.stop_at)
    res = run_demo(env, cfg)

    print(f"success={res.success}  attempts={res.attempts}  elapsed={res.elapsed_s:.1f}s")
    print(f"final_distance={res.final_distance_m}  final_bearing={res.final_bearing_deg}")
    print(f"pointed={res.pointed_bearing_deg}  confirm_conf={res.confirm_conf}")
    print("\nstages:")
    for s in res.log:
        print(f"  {s.t:6.2f}s  {s.stage:14s} {s.detail}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res.as_dict(), ensure_ascii=False, indent=2),
                                 encoding="utf-8")
        print(f"\njson -> {args.json_out}")
    return 0 if res.success else 1


def mode_selftest(argv: list[str]) -> int:
    checks: list[tuple[str, bool]] = []
    model = load_model(DEFAULT_MODEL)

    # 1. bearing maths
    centre = bearing_from_bbox((IMAGE_W / 2 - 20, 200, IMAGE_W / 2 + 20, 260))
    checks.append(("centre box -> 0 deg", abs(centre) < 1e-6))
    left = bearing_from_bbox((IMAGE_W * 3 / 4 - 20, 200, IMAGE_W * 3 / 4 + 20, 260))
    checks.append(("right-half box -> negative bearing", left < 0))

    # 2. full rehearsal succeeds and stops at/after the limit
    env = SimEnv(target_bearing_deg=120.0, target_dist_m=1.25, model=model)
    res = run_demo(env, DemoConfig())
    checks.append(("rehearsal success", res.success))
    checks.append(("one attempt", res.attempts == 1))
    checks.append(("stopped at/after stop_at", res.final_distance_m is not None
                   and res.final_distance_m >= 0.60 - 0.06))
    checks.append(("pointed at target bearing", res.pointed_bearing_deg is not None
                   and abs(res.pointed_bearing_deg) < 15.0))
    checks.append(("under 3 min", res.elapsed_s < 180.0))
    checks.append(("no collision (distance > 0.5)", res.final_distance_m >= 0.5))

    # 3. target behind the robot: still found by the sweep
    env2 = SimEnv(target_bearing_deg=200.0, target_dist_m=1.20, model=model)
    res2 = run_demo(env2, DemoConfig())
    checks.append(("target behind found", res2.success))

    # 4. target out of range of the stop rule -> still stops safely
    env3 = SimEnv(target_bearing_deg=60.0, target_dist_m=0.55, model=model)
    res3 = run_demo(env3, DemoConfig())
    checks.append(("starts inside stop radius -> no forward crash",
                   res3.final_distance_m is None or res3.final_distance_m >= 0.5))

    # 4b. a far-away detection must be handled by the coarse-to-fine path
    #     (2026-12-02: a 3.3 m scope was detected first; with a single scope in the
    #     room we must reach it, not skip it)
    class FarUntilClose(SimEnv):
        """Reports a far (under-covered) box until driven close enough."""

        def __init__(self):
            super().__init__(target_bearing_deg=90.0, target_dist_m=1.20, model=model)
            self.drives = 0

        def detect_scope(self, fast: bool = False):
            if self.drives < 2:
                return True, (300.0, 180.0, 350.0, 220.0), 0.9   # ~3.25 m
            return super().detect_scope()

        def measure_width(self, min_spread: float = 0.04, check_growth: bool = True):
            if self.drives < 2:
                return 50.0
            return super().measure_width()

        def drive_m(self, meters, settle_s=0.0):
            self.drives += 1
            return meters

    env_far = FarUntilClose()
    res_far = run_demo(env_far, DemoConfig(allow_far_approach=True))
    checks.append(("far detection handled, still succeeds", res_far.success))
    checks.append(("far detection went through coarse phase", any(
        s.stage == "S2_coarse" for s in res_far.log)))

    # 4e. width-based stop (D19): the approach must stop when the tracked width
    #     reaches the calibrated W_stop, without any distance model
    class GrowingWidthEnv(SimEnv):
        def __init__(self):
            super().__init__(target_bearing_deg=0.0, target_dist_m=1.20, model=model)
            self._w = 60.0

        def measure_width(self, min_spread: float = 0.04, check_growth: bool = True):
            return self._w

        def forward(self, v):
            self._w += float(v) * 400.0

    env_w = GrowingWidthEnv()
    res_w = DemoResult(success=False)
    stage_approach_width(env_w, DemoConfig(stop_width_px=110.0), res_w)
    checks.append(("width stop reached", res_w.width_stop_reached))
    checks.append(("width stop did not overshoot", env_w._w >= 110.0 and env_w._w < 110.0 + 60))

    # 4c. square-up: with the robot 10 deg off perpendicular the stage must
    #     rotate until the desk edge is horizontal within tolerance
    env_sq = SimEnv(target_bearing_deg=90.0, target_dist_m=1.20, model=model)
    env_sq.heading = 80.0                         # target at 90 -> 10 deg off
    _before = env_sq._target_bearing()
    _res = DemoResult(success=False)
    _tilt_after = stage_square_up(env_sq, DemoConfig(), _res)
    checks.append((f"square-up started {_before:+.0f} deg off", 5 < abs(_before) < 25))
    # With MIN_TURN_DEG a leftover tilt below ~10 deg is accepted rather than
    # chased with sub-10-deg pulses (they do not execute reliably), so the
    # post-condition is the drive gate, not the ideal 2 deg.
    checks.append(("square-up leaves tilt within the drive gate",
                   _tilt_after is not None and abs(_tilt_after) <= DemoConfig().max_drive_tilt_deg))

    # 4d. far approach is OFF by default: a far target must NOT be driven at
    env_far2 = FarUntilClose()
    res_far2 = run_demo(env_far2, DemoConfig())
    checks.append(("far approach disabled by default -> no driving", not res_far2.success))
    checks.append(("far approach disabled -> zero chunks driven", env_far2.drives == 0))

    # 5. retry path: an impossible confidence threshold must burn all attempts
    env4 = SimEnv(target_bearing_deg=90.0, target_dist_m=1.20, model=model)
    res4 = run_demo(env4, DemoConfig(confirm_min_conf=0.99, max_attempts=2))
    checks.append(("impossible confirm -> not successful", not res4.success))
    checks.append(("impossible confirm -> used all attempts", res4.attempts == 2))
    checks.append(("retry logged", any(s.stage == "S6_retry" for s in res4.log)))

    # 6. behind-target rehearsal stays inside the 3 minute budget
    checks.append(("behind target under 3 min", res2.elapsed_s < 180.0))

    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    all_ok = all(c[1] for c in checks)
    print("selftest:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


def mode_live(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="live")
    ap.add_argument("--camera", required=True)
    ap.add_argument("--stop-at", type=float, default=0.60)
    ap.add_argument("--step-deg", type=float, default=45.0)
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--deg-per-s", type=float, default=20.0)
    ap.add_argument("--record", type=Path, default=None)
    ap.add_argument("--go", action="store_true", help="真的让机器人动；不加则拒绝运行")
    args = ap.parse_args(argv)

    if not args.go:
        raise SystemExit(
            "demo live 会连续驱动机器人（转向+前进），必须显式加 --go；"
            "并先确认 locks/robot.lock 与人当次许可。"
        )
    print("live 模式骨架已就绪，但完整接线（相机/ZMQ/VLM/手臂）在 D5 前需要联调。")
    print("先用 rehearsal 验证编排；真机逐步用 live_scan / live_approach 单独验证各段。")
    return 2


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    table = {"selftest": mode_selftest, "rehearsal": mode_rehearsal, "live": mode_live}
    if cmd not in table:
        print(f"unknown: {cmd}")
        return 2
    return table[cmd](rest)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
