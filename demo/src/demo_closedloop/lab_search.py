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
                 max_total_travel_m: float = 1.80,
                 route: list | None = None) -> None:
        self.waypoints = waypoints
        self.step_m = step_m
        self.headings = headings
        self.stop_at_m = stop_at_m
        self.max_total_travel_m = max_total_travel_m
        # When set, a route script (from parse_route) replaces the straight
        # waypoint walk -- this is what lets us patrol a U-shaped aisle.
        self.route = route or []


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


def look_around(env, headings: int, step_deg: float | None = None) -> tuple[bool, object, float]:
    """Scan `headings` positions; return (found, bbox, conf) on the first hit.

    The step defaults to 360/headings so the sweep has no blind gaps.  With the
    old fixed 90 deg step and a 60 deg camera FOV, four headings left 30 deg gaps
    between sectors -- a target 40 deg off-axis could be missed by every heading.
    """
    if step_deg is None:
        step_deg = 360.0 / max(1, int(headings))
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


def parse_route(spec: str) -> list[tuple[str, float]]:
    """Parse a patrol route like "F100,T-90,F150,T180,F150".

    Tokens:
        F<cm>   drive forward that many centimetres
        T<deg>  turn in place (positive = left / CCW, negative = right)
        L       not needed -- a look-around runs after every token by default

    This exists because the final goal is "cross the corridor and find the
    oscilloscope", which needs a route (a U-shaped aisle), not just "drive
    straight and look".  The route is a *script*, not a map: we still have no
    localisation, so following it is open-loop with a human spotter.  This is
    deliberately the cheap version -- the navigation group's map/waypoints can
    later replace the numbers, but the execution stays ours.
    """
    out: list[tuple[str, float]] = []
    for raw in spec.replace(" ", "").split(","):
        if not raw:
            continue
        kind = raw[0].upper()
        if kind not in ("F", "T"):
            raise ValueError(f"route token must start with F or T: {raw!r}")
        num = float(raw[1:])
        if kind == "F" and num <= 0:
            raise ValueError(f"forward distance must be > 0: {raw!r}")
        out.append((kind, num))
    if not out:
        raise ValueError("empty route")
    return out


def run_route(env, cfg: LabSearchConfig, log=print):
    """Execute a route, looking around after every token; approach on a hit."""
    travel = 0.0
    actions = cfg.route
    for i, (kind, val) in enumerate(actions):
        if hasattr(env, "waypoint"):
            env.waypoint = i
        log(f"[route {i + 1}/{len(actions)}] {kind}{val:+.0f} 后环视 ...")
        if kind == "F":
            meters = val / 100.0
            if travel + meters > cfg.max_total_travel_m:
                log(f"  总行程将超过 {cfg.max_total_travel_m} m，停止")
                return False, {"travel_m": round(travel, 2), "reason": "travel_cap"}
            drive_forward_m(env, meters)
            travel += meters
        else:
            env.turn_by(val, settle_s=1.0)

        found, bbox, conf = look_around(env, cfg.headings)
        if not found:
            log("  未找到，继续路线")
            continue
        ok, info = _try_approach(env, cfg, bbox, conf, log)
        if ok:
            info["travel_m"] = round(travel, 2)
            return True, info
        log("  接近未成功，继续路线")
    return False, {"travel_m": round(travel, 2), "reason": "route_exhausted"}


def _try_approach(env, cfg: LabSearchConfig, bbox, conf, log=print):
    """Align + approach + confirm on a candidate. Returns (ok, info).

    Shared by the plain waypoint patrol and the route patrol so the safety
    logic lives in exactly one place.
    """
    dcfg = demo_sequence.DemoConfig(stop_at_m=cfg.stop_at_m, step_deg=90.0,
                                    count=cfg.headings)
    res = demo_sequence.DemoResult(success=False)
    bearing = demo_sequence.bearing_from_bbox(bbox)
    demo_sequence.stage_align(env, dcfg, bearing, res)

    found2, bbox2, _conf2 = env.detect_scope()
    if not found2:
        return False, {"reason": "lost_after_align"}
    residual = demo_sequence.bearing_from_bbox(bbox2)
    if abs(residual) > dcfg.align_tol_deg:
        demo_sequence.stage_align(env, dcfg, residual, res)
        found2, bbox2, _conf2 = env.detect_scope()
        residual = demo_sequence.bearing_from_bbox(bbox2) if found2 else 999.0
    if not found2 or abs(residual) > dcfg.align_tol_deg:
        return False, {"reason": f"bearing {residual:+.1f}"}

    if bbox2 is not None:
        d0 = env.width_to_distance(float(bbox2[2]) - float(bbox2[0]))
        if d0 is not None and not (cfg.stop_at_m + 0.10 <= d0 <= 2.00):
            return False, {"reason": f"distance {d0:.2f} implausible"}

    dist = demo_sequence.stage_approach(env, dcfg, res)
    ok = demo_sequence.stage_confirm(env, dcfg, res)
    log(f"  接近完成：距离 {dist}  确认={ok}")
    return bool(ok), {"stop_distance_m": dist, "confirmed": ok}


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
        ok, info = _try_approach(env, cfg, bbox, conf, log)
        if ok:
            info.update({"waypoint": wp, "travel_m": travel,
                         "vlm_calls": getattr(env, "vlm_calls", 0) - vlm_before})
            return True, info
        log("  接近未成功，继续巡逻")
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

    # --- route (U-shaped aisle patrol) ---------------------------------
    r = parse_route("F100,T-90,F150")
    checks.append(("parse_route kinds", [k for k, _ in r] == ["F", "T", "F"]))
    checks.append(("parse_route values", [v for _, v in r] == [100.0, -90.0, 150.0]))
    checks.append(("parse_route tolerates spaces", len(parse_route(" F50 , T90 ")) == 2))
    for bad in ("X100", "F0", "", "F"):
        try:
            parse_route(bad)
            checks.append((f"parse_route rejects {bad!r}", False))
        except ValueError:
            checks.append((f"parse_route rejects {bad!r}", True))

    # hit on the very first look -> success without travelling
    env_r = FakeEnv(find_at_waypoint=0)
    ok_r, info_r = run_route(env_r, LabSearchConfig(route=parse_route("F100,T-90,F100")),
                             log=lambda *a: None)
    checks.append(("route finds at first stop", ok_r))
    checks.append(("route hit -> travel is 1 m (forward before look)", abs(info_r["travel_m"] - 1.0) < 1e-9))

    # nothing found -> route exhausted without exceeding the travel cap
    env_r2 = FakeEnv(find_at_waypoint=99)
    ok_r2, info_r2 = run_route(env_r2, LabSearchConfig(route=parse_route("F100,F100,F100")),
                               log=lambda *a: None)
    checks.append(("route exhausted -> failure", not ok_r2))
    checks.append(("route respects travel cap",
                   info_r2["travel_m"] <= 1.80 + 1e-9 or info_r2.get("reason") == "travel_cap"))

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
    ap.add_argument("--route", default="",
                    help="路线脚本，例如 F100,T-90,F150 —— 每个动作后环视一次；"
                         "用于跨过道搜索（替代直线航点）")
    ap.add_argument("--go", action="store_true")
    args = ap.parse_args(argv)

    route = parse_route(args.route) if args.route else []

    if not args.go:
        print("[dry-run] 不加 --go 不会动。")
        if route:
            print("  路线: " + " -> ".join(f"{k}{v:+.0f}" for k, v in route))
            print(f"  每个动作后环视 {args.headings} 档；找到则接近到 {args.stop_at} m")
        else:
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
                              max_total_travel_m=args.max_travel_m, route=route)
        if route:
            ok, info = run_route(env, cfg)
        else:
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
