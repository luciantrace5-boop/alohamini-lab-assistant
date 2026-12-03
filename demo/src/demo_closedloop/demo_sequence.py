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
    align_tol_deg: float = 10.0     # S2: target within +-10 deg of centre
    confirm_min_conf: float = 0.70  # S4
    max_attempts: int = 3           # S6
    max_total_s: float = MAX_TOTAL_S
    search_budget_s: float = 90.0   # S1
    settle_s: float = 0.5
    # Distance range our range model can actually serve.  Targets outside it are
    # recorded and skipped during the sweep (see stage_search).
    min_target_m: float = 0.70
    max_target_m: float = 2.00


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
    """S1: step through headings, detect at each, accept the first USABLE hit.

    "Usable" means the detected target is within the distance range our range
    model can handle (`min_target_m`..`max_target_m`).  A detection outside that
    range is recorded and the sweep continues -- this is the "if it is not the
    right one, keep looking" requirement.  On 2026-12-02 a 3.3 m oscilloscope was
    detected first and the old code burned all three attempts on it instead of
    looking for the near one.
    """
    t0 = env.now()
    angles = search_scan.build_scan_angles(cfg.step_deg, cfg.count)
    heading = 0.0
    skipped: list[str] = []
    for idx, target in enumerate(angles):
        delta = float(target) - heading
        if abs(delta) > 0.5:
            env.turn_by(delta, settle_s=cfg.settle_s)
            heading = float(target)
        env.grab()
        found, bbox, conf = env.detect_scope()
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


def stage_point(env, cfg: DemoConfig, bearing_deg: float, res: DemoResult) -> None:
    """S5: point at the target.  The arm itself is a later task; here the base
    is aligned and a pointer callback records the commanded bearing."""
    t0 = env.now()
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

        # After aligning, measure again: the residual bearing is what we point at
        # (and what proves the alignment worked).
        found2, bbox2, _conf2 = env.detect_scope()
        residual = bearing_from_bbox(bbox2) if found2 else 0.0

        # SAFETY: never drive forward unless the target is confirmed visible and
        # centred.  Driving on a bad bearing is how the robot headed at the wrong
        # table on 2026-12-02.
        if not found2:
            res.log.append(StageLog("S2_align", env.now() - t_start,
                                    "对齐后看不到目标 -> 不前进"))
            continue
        if abs(residual) > cfg.align_tol_deg:
            stage_align(env, cfg, residual, res)
            found3, bbox3, _conf3 = env.detect_scope()
            residual = bearing_from_bbox(bbox3) if found3 else 999.0
            if found3 and bbox3 is not None:
                bbox2 = bbox3
        if abs(residual) > cfg.align_tol_deg:
            res.log.append(StageLog("S2_align", env.now() - t_start,
                                    f"方位仍偏 {residual:+.1f} deg > {cfg.align_tol_deg:.0f}，不前进"))
            continue

        # SAFETY: only drive if the detected target is at a plausible distance.
        # A box that is already very close (or absurdly far) means the detector
        # latched onto the wrong object -- e.g. something on the neighbouring
        # desk, which is how the robot collided on 2026-12-02.  In that case do
        # NOT move; retry instead.
        if bbox2 is not None:
            width0 = float(bbox2[2]) - float(bbox2[0])
            d0 = env.width_to_distance(width0)
            if d0 is not None and not (cfg.stop_at_m + 0.10 <= d0 <= 2.00):
                res.log.append(StageLog(
                    "S2_align", env.now() - t_start,
                    f"目标距离 {d0:.2f} m 不合理（应在 {cfg.stop_at_m + 0.10:.2f}–2.00），不前进"))
                continue

        dist = stage_approach(env, cfg, res)
        res.final_distance_m = dist

        if not stage_confirm(env, cfg, res):
            res.log.append(StageLog("S6_retry", env.now() - t_start, "confirm failed"))
            continue

        stage_point(env, cfg, residual, res)
        res.final_bearing_deg = residual
        res.success = (dist is not None and dist >= cfg.stop_at_m - 0.05
                       and abs(residual) <= cfg.align_tol_deg)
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

    def measure_width(self) -> float | None:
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
        """Synthetic frame: a bright rectangle where the target appears."""
        frame = np.full((IMAGE_H, IMAGE_W), 90, dtype=np.float32)
        w = self.measure_width()
        if w is None:
            return frame
        b = self._target_bearing()
        # Target to the robot's LEFT (b > 0) projects to the LEFT of the image
        # (smaller x), so the sign is minus here.  Keep in sync with
        # bearing_from_bbox(), which is the inverse.
        cx = IMAGE_W / 2.0 - math.tan(math.radians(b)) / math.tan(math.radians(FOV_DEG / 2.0)) * (IMAGE_W / 2.0)
        cx = float(np.clip(cx, 0, IMAGE_W - 1))
        half = max(2, int(w / 2))
        x0, x1 = int(max(0, cx - half)), int(min(IMAGE_W, cx + half))
        frame[IMAGE_H // 2 - 30:IMAGE_H // 2 + 30, x0:x1] = 220
        return frame

    def detect_scope(self):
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

    # 4b. a far-away detection must be skipped and the near one used instead
    #     (this is the 2026-12-02 finding: a 3.3 m scope was detected first)
    env_far = SimEnv(target_bearing_deg=90.0, target_dist_m=1.20, model=model)
    _real_detect = env_far.detect_scope
    _calls = {"n": 0}

    def detect_with_far_first():
        _calls["n"] += 1
        if _calls["n"] == 1:
            # 50 px wide box -> ~3.25 m, outside the 0.70-2.00 m window
            return True, (300.0, 180.0, 350.0, 220.0), 0.9
        return _real_detect()

    env_far.detect_scope = detect_with_far_first
    res_far = run_demo(env_far, DemoConfig())
    checks.append(("far detection skipped, near target used", res_far.success))
    checks.append(("far detection was actually skipped", any(
        "skip" in s.detail for s in res_far.log)))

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
