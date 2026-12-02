#!/usr/bin/env python3
"""Lab search: patrol the aisle in waypoints, look around at each, and when an
oscilloscope is spotted, align -> approach -> confirm.

This is the "find it somewhere in the lab" layer on top of the pieces already
validated on hardware:

    live_scan.YawController   in-place turns (>=4 s pulses, ~23.7 deg/s measured)
    live_approach             tracker + distance model + stop guard
    demo_sequence             align / approach / confirm stages
    demo_live.LiveEnv         real camera + ZMQ + VLM, with the safety gates

Strategy (deliberately simple, because we have no map/localisation/obstacle
sensors -- that is the navigation group's domain, see
docs/handoff/nav-group-request-1202.md):

    for each waypoint:
        look around (N headings, VLM at each)
        if found and confirmed -> align + approach + confirm -> done
        else -> drive forward `--step-cm`
    after `--waypoints` steps without a hit -> report "not found"

Safety: every forward step is small (default 25 cm), the total travel is capped,
and forward motion only happens after a look-around cycle in which nothing was
found.  A human spotter is still required: we have no obstacle detection.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import demo_sequence
import live_approach
import live_scan
import search_scan

DEFAULT_CAMERA = "/dev/v4l/by-id/usb-170428-_Integrated_Webcam_HD-video-index0"
DEFAULT_MODEL = Path(__file__).with_name("scope_range_model.json")

# Open-loop forward: measured 2026-12-01 that commanding x.vel=0.08 m/s for
# delta/0.08 seconds lands within ~1 cm per 30 cm (29 cm measured).
FORWARD_CMD_MPS = 0.08


def drive_forward_m(env, meters: float, settle_s: float = 0.8) -> float:
    """Open-loop drive forward `meters`, ending with a zero burst.  Returns metres issued."""
    meters = float(meters)
    if meters <= 0:
        return 0.0
    duration = meters / FORWARD_CMD_MPS
    fast = bool(getattr(env, "fast", False))   # selftest double: skip real waits
    t0 = time.monotonic()
    while time.monotonic() - t0 < duration:
        env.forward(FORWARD_CMD_MPS)
        if fast:
            break
        time.sleep(live_scan.SEND_INTERVAL_S)
    # stop burst
    for _ in range(0 if fast else 20):
        env.forward(0.0)
        time.sleep(live_scan.SEND_INTERVAL_S)
    if not fast:
        time.sleep(settle_s)
    return meters


class LabSearchConfig:
    def __init__(self, waypoints: int = 6, step_m: float = 0.25,
                 headings: int = 4, stop_at_m: float = 0.60,
                 max_total_travel_m: float = 1.80) -> None:
        self.waypoints = waypoints
        self.step_m = step_m
        self.headings = headings
        self.stop_at_m = stop_at_m
        self.max_total_travel_m = max_total_travel_m


class FakeEnv:
    """Selftest double: pretends the scope is detectable at a given waypoint."""

    fast = True

    def __init__(self, find_at_waypoint: int) -> None:
        self.find_at_waypoint = find_at_waypoint
        self.waypoint = 0
        self._width = 120.0
        self._t = 0.0

    def now(self) -> float:
        return self._t

    def grab(self):
        return None

    def detect_scope(self):
        if self.waypoint == self.find_at_waypoint:
            return True, (280.0, 160.0, 400.0, 220.0), 0.9
        return False, None, 0.0

    def measure_width(self):
        # grow steadily so the approach guard reaches its stop threshold quickly
        self._width = min(300.0, self._width + 25.0)
        return self._width

    def turn_by(self, delta, settle_s=0.0):
        return delta

    def forward(self, v):
        pass

    def width_to_distance(self, w):
        # Use the real model so the guard sees a plausible, shrinking distance.
        if w is None or w <= 1.0:
            return None
        return 171.24 / float(w) - 0.178

    def tick(self):
        self._t += 0.05


def look_around(env, headings: int, step_deg: float = 90.0) -> tuple[bool, object, float]:
    """Scan `headings` positions; return (found, bbox, conf) on the first hit."""
    angles = search_scan.build_scan_angles(step_deg, headings)
    state = {"last": 0.0}

    def on_turn(target_deg):
        delta = float(target_deg) - state["last"]
        if abs(delta) > 0.5:
            env.turn_by(delta, settle_s=1.0)
            state["last"] = float(target_deg)

    class _Det:
        def detect(self, frame):
            found, bbox, conf = env.detect_scope()
            if found:
                return search_scan.Detection(True, bbox=bbox, conf=conf)
            return search_scan.Detection(False, conf=conf)

    res = search_scan.run_scan(angles, _Det(), env.grab, on_turn=on_turn)
    if res.found and res.candidate is not None:
        return True, res.candidate.bbox, (res.candidate.conf or 0.0)
    return False, None, 0.0


def run_lab_search(env, cfg: LabSearchConfig, log=print):
    """Returns (success, info dict)."""
    travel = 0.0
    vlm_before = getattr(env, "vlm_calls", 0)
    for wp in range(cfg.waypoints):
        if hasattr(env, "waypoint"):
            env.waypoint = wp          # selftest double uses this to decide visibility
        log(f"[waypoint {wp + 1}/{cfg.waypoints}] 环视 {cfg.headings} 个方位 ...")
        found, bbox, conf = look_around(env, cfg.headings)
        if not found:
            log(f"  未找到；前进 {cfg.step_m * 100:.0f} cm")
            if travel + cfg.step_m > cfg.max_total_travel_m:
                log(f"  总行程将超过 {cfg.max_total_travel_m} m，停止巡逻")
                break
            drive_forward_m(env, cfg.step_m)
            travel += cfg.step_m
            continue

        log(f"  发现候选：bbox={tuple(round(float(v)) for v in bbox)} conf={conf}")
        dcfg = demo_sequence.DemoConfig(stop_at_m=cfg.stop_at_m, step_deg=90.0, count=cfg.headings)
        res = demo_sequence.DemoResult(success=False)
        bearing = demo_sequence.bearing_from_bbox(bbox)
        demo_sequence.stage_align(env, dcfg, bearing, res)

        found2, bbox2, _conf2 = env.detect_scope()
        if not found2:
            log("  对齐后看不到目标，继续巡逻")
            continue
        residual = demo_sequence.bearing_from_bbox(bbox2)
        if abs(residual) > dcfg.align_tol_deg:
            demo_sequence.stage_align(env, dcfg, residual, res)
            found2, bbox2, _conf2 = env.detect_scope()
            residual = demo_sequence.bearing_from_bbox(bbox2) if found2 else 999.0
        if not found2 or abs(residual) > dcfg.align_tol_deg:
            log(f"  方位仍偏（{residual:+.1f} deg），不前进")
            continue

        if bbox2 is not None:
            w0 = float(bbox2[2]) - float(bbox2[0])
            d0 = env.width_to_distance(w0)
            if d0 is not None and not (cfg.stop_at_m + 0.10 <= d0 <= 2.00):
                log(f"  目标距离 {d0:.2f} m 不合理，不前进")
                continue

        dist = demo_sequence.stage_approach(env, dcfg, res)
        ok = demo_sequence.stage_confirm(env, dcfg, res)
        info = {"waypoint": wp, "stop_distance_m": dist, "confirmed": ok,
                "travel_m": travel, "vlm_calls": getattr(env, "vlm_calls", 0) - vlm_before}
        log(f"  接近完成：距离 {dist}  确认={ok}")
        return bool(ok), info
    return False, {"waypoint": None, "stop_distance_m": None, "confirmed": False,
                   "travel_m": travel, "vlm_calls": getattr(env, "vlm_calls", 0) - vlm_before}


def mode_selftest(argv: list[str]) -> int:
    checks: list[tuple[str, bool]] = []

    # found at first waypoint
    env = FakeEnv(find_at_waypoint=0)
    ok, info = run_lab_search(env, LabSearchConfig(), log=lambda *a: None)
    checks.append(("finds at waypoint 0", ok))
    checks.append(("no travel needed", info["travel_m"] == 0.0))

    # found at third waypoint -> two forward steps
    env2 = FakeEnv(find_at_waypoint=2)
    ok2, info2 = run_lab_search(env2, LabSearchConfig(), log=lambda *a: None)
    checks.append(("finds at waypoint 2", ok2))
    checks.append(("travel 2 steps", abs(info2["travel_m"] - 0.50) < 1e-9))

    # never found -> gives up, travel capped
    env3 = FakeEnv(find_at_waypoint=99)
    ok3, info3 = run_lab_search(env3, LabSearchConfig(), log=lambda *a: None)
    checks.append(("not found -> failure", not ok3))
    checks.append(("travel capped", info3["travel_m"] <= 1.80 + 1e-9))

    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    all_ok = all(c[1] for c in checks)
    print("selftest:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


def mode_run(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="run")
    ap.add_argument("--camera", default=DEFAULT_CAMERA)
    ap.add_argument("--waypoints", type=int, default=6)
    ap.add_argument("--step-cm", type=float, default=25.0)
    ap.add_argument("--headings", type=int, default=4)
    ap.add_argument("--stop-at", type=float, default=0.60)
    ap.add_argument("--max-travel-m", type=float, default=1.80)
    ap.add_argument("--cmd-dps", type=float, default=30.0)
    ap.add_argument("--actual-dps", type=float, default=23.75)
    ap.add_argument("--record", type=Path, default=None)
    ap.add_argument("--look-only", action="store_true",
                    help="只做一次环视并报告结果，绝不前进、绝不接近（安全验证用）")
    ap.add_argument("--go", action="store_true")
    args = ap.parse_args(argv)

    if not args.go:
        print("[dry-run] 不加 --go 不会动。")
        print(f"  计划: {args.waypoints} 个航点 x (环视 {args.headings} 档 + 前进 {args.step_cm}cm)")
        print(f"  总行程上限 {args.max_travel_m} m；找到后接近到 {args.stop_at} m 并确认")
        return 0

    import demo_live

    model = json.loads(DEFAULT_MODEL.read_text(encoding="utf-8"))
    env = demo_live.LiveEnv(camera=args.camera, cmd_dps=args.cmd_dps,
                            actual_dps=args.actual_dps, go=True,
                            record_dir=args.record, model=model)
    try:
        if args.look_only:
            print(f"[look-only] 原地环视 {args.headings} 个方位（不前进、不接近）")
            found, bbox, conf = look_around(env, args.headings)
            if found:
                bearing = demo_sequence.bearing_from_bbox(bbox)
                print(f"RESULT: FOUND bbox={tuple(round(float(v)) for v in bbox)} "
                      f"conf={conf:.2f} bearing={bearing:+.1f} deg")
            else:
                print("RESULT: NOT_FOUND（本次环视没有检测到示波器）")
            return 0 if found else 1

        cfg = LabSearchConfig(waypoints=args.waypoints, step_m=args.step_cm / 100.0,
                              headings=args.headings, stop_at_m=args.stop_at,
                              max_total_travel_m=args.max_travel_m)
        ok, info = run_lab_search(env, cfg)
    finally:
        env.close()
    print("\nRESULT:", json.dumps({"success": ok, **info}, ensure_ascii=False))
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    table = {"selftest": mode_selftest, "run": mode_run}
    if cmd not in table:
        print(f"unknown: {cmd}")
        return 2
    return table[cmd](rest)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
