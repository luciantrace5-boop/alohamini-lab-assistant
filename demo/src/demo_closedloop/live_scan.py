#!/usr/bin/env python3
"""Live search: turn in place by fixed steps, detect at each stop, stop on a hit.

This wires the already-validated `search_scan` orchestration to the real chassis
(through the lekiwi host's ZMQ socket) and to the real camera / VLM.

Modes
-----
    selftest                     # no hardware: turn/frame/detect sequencing only
    yaw-calib                    # measure deg/s: turn for T seconds, you measure the angle
    scan --camera <by-id> [--go] # the actual sweep (dry-run unless --go)

Why open-loop turning
---------------------
There is no yaw feedback yet, and `theta.vel` is deg/s, so a turn of `delta_deg`
is `delta_deg / deg_per_s` seconds of constant `theta.vel`.  `deg_per_s` must be
measured once per session with `yaw-calib` (a known command + measure the angle).

Sign convention (measured 2026-12-01, DECISIONS D13):
`theta.vel = +` turns counter-clockwise = to the robot's LEFT = increasing heading.

Safety
------
* Default is dry-run: prints the plan, sends nothing.
* `--go` requires that port 5555 is listening (ZMQ PUSH to a dead host silently
  drops, which would look like success).
* Every exit path sends a zero burst.
* Caps: `deg_per_s` <= 30, a single turn <= 120 deg.
* Never touches the host lifecycle (systemd owns it).
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

import search_scan

DEFAULT_ADDR = "tcp://127.0.0.1:5555"
MAX_YAW_DPS = 30.0
MAX_TURN_DEG = 120.0
ZERO_FRAMES = 40
SEND_INTERVAL_S = 0.05


# --------------------------------------------------------------------------
# chassis yaw
# --------------------------------------------------------------------------

class YawController:
    """Open-loop in-place turns through the lekiwi host ZMQ command socket."""

    def __init__(self, addr: str = DEFAULT_ADDR, deg_per_s: float = 20.0,
                 go: bool = False) -> None:
        if deg_per_s <= 0:
            raise SystemExit("deg_per_s must be positive (measure it with yaw-calib)")
        if deg_per_s > MAX_YAW_DPS:
            raise SystemExit(
                f"deg_per_s {deg_per_s} > cap {MAX_YAW_DPS}; recalibrate or raise the cap deliberately"
            )
        self.addr = addr
        self.deg_per_s = float(deg_per_s)
        self.go = bool(go)
        self.sent_frames = 0
        self.turned_deg = 0.0
        self._sock = None
        self._ctx = None

    # -- lifecycle -------------------------------------------------------
    def open(self) -> None:
        parsed = urlparse(self.addr)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 5555
        try:
            with socket.create_connection((host, port), timeout=1.0):
                pass
        except OSError as exc:
            raise SystemExit(
                f"{self.addr} 没有监听（{exc}）。lekiwi_host 没起来，拒绝运动。"
            ) from exc
        import zmq

        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.PUSH)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.connect(self.addr)
        time.sleep(0.15)

    def close(self) -> None:
        if self._sock is None:
            return
        stop = json.dumps({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
        sent = 0
        for _ in range(ZERO_FRAMES):
            try:
                self._sock.send_string(stop)
                sent += 1
            except Exception:
                pass
            time.sleep(SEND_INTERVAL_S)
        try:
            self._sock.close(0)
            self._ctx.term()
        except Exception:
            pass
        print(f"[yaw] zero burst {sent}/{ZERO_FRAMES}")

    # -- one turn --------------------------------------------------------
    def turn_to(self, target_heading_deg: float, current_heading_deg: float,
                settle_s: float = 0.8) -> float:
        """Turn from current to target heading; returns the new heading.

        Positive heading = robot's left (CCW), matching theta.vel = +.
        """
        delta = float(target_heading_deg) - float(current_heading_deg)
        if abs(delta) < 0.5:
            return float(current_heading_deg)
        if abs(delta) > MAX_TURN_DEG + 1e-9:
            raise SystemExit(f"单次转向 {delta:.1f} deg 超过上限 {MAX_TURN_DEG}，拒绝")

        sign = 1.0 if delta > 0 else -1.0
        duration = abs(delta) / self.deg_per_s
        if not self.go:
            print(f"  [dry-run] 从 {current_heading_deg:+.0f} 转到 {target_heading_deg:+.0f}"
                  f"（{'左' if sign > 0 else '右'} {abs(delta):.0f} deg，约 {duration:.2f}s）")
            return float(target_heading_deg)

        payload = json.dumps({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": sign * self.deg_per_s})
        stop = json.dumps({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
        t0 = time.perf_counter()
        try:
            while time.perf_counter() - t0 < duration:
                self._sock.send_string(payload)
                self.sent_frames += 1
                time.sleep(SEND_INTERVAL_S)
        finally:
            for _ in range(10):
                try:
                    self._sock.send_string(stop)
                except Exception:
                    pass
                time.sleep(SEND_INTERVAL_S)
        self.turned_deg += delta
        time.sleep(settle_s)  # let the chassis stop and the camera settle
        return float(target_heading_deg)


# --------------------------------------------------------------------------
# frame source / detector
# --------------------------------------------------------------------------

class CameraFrames:
    """Grab grey frames from a V4L2 camera."""

    def __init__(self, device: str, warmup: int = 3) -> None:
        import cv2

        self.cv2 = cv2
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera {device}")
        for _ in range(warmup):
            self.cap.read()

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        return self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2GRAY).astype(np.float32)

    def close(self) -> None:
        try:
            self.cap.release()
        except Exception:
            pass


def make_vlm_detector():
    """Real detector: reuses search_scan.VlmDetector (needs vision.env on the Pi)."""
    return search_scan.VlmDetector()


# --------------------------------------------------------------------------
# modes
# --------------------------------------------------------------------------

def mode_selftest(argv: list[str]) -> int:
    checks: list[tuple[str, bool]] = []

    class FakeYaw(YawController):
        """Records commanded deltas instead of sending them."""

        def __init__(self):
            super().__init__(go=True, deg_per_s=20.0)
            self.calls: list[float] = []

        def turn_to(self, target, current, settle_s=0.0):
            self.calls.append(target - current)
            return float(target)

    class Gated(search_scan.EmptyDetector):
        """Hits on the Nth detect() call."""

        def __init__(self, hit_at: int):
            self.hit_at = hit_at
            self.n = 0

        def detect(self, frame):
            self.n += 1
            if self.n >= self.hit_at:
                return search_scan.Detection(True, bbox=(10.0, 20.0, 30.0, 40.0), conf=0.9)
            return search_scan.Detection(False, conf=0.0, meta={"reason": "gated"})

    frames = lambda: np.zeros((8, 8), dtype=np.float32)

    angles = search_scan.build_scan_angles(45.0, 8)
    yaw = FakeYaw()
    heading = {"deg": 0.0}

    def on_turn(target_deg):
        heading["deg"] = yaw.turn_to(target_deg, heading["deg"])

    res = search_scan.run_scan(angles, Gated(4), frames, on_turn=on_turn)
    checks.append(("hit path found", res.found))
    checks.append(("hit heading 135", res.candidate is not None and res.candidate.angle_deg == 135.0))
    # on_turn is called for every heading including the first (delta 0 = no turn)
    checks.append(("hit path turns: 0 then 3x45", yaw.calls == [0.0, 45.0, 45.0, 45.0]))
    checks.append(("final heading 135", heading["deg"] == 135.0))

    yaw2 = FakeYaw()
    heading2 = {"deg": 0.0}

    def on_turn2(target_deg):
        heading2["deg"] = yaw2.turn_to(target_deg, heading2["deg"])

    res2 = search_scan.run_scan(angles, search_scan.EmptyDetector(), frames, on_turn=on_turn2)
    checks.append(("miss path not found", not res2.found))
    checks.append(("miss path swept 8 headings", res2.scanned_angles == angles))
    checks.append(("miss path calls on_turn 8 times", len(yaw2.calls) == 8))
    checks.append(("miss path real deltas all +45", all(abs(c - 45.0) < 1e-9 for c in yaw2.calls[1:])))
    checks.append(("miss path final heading 315", heading2["deg"] == 315.0))

    # caps
    try:
        YawController(go=False, deg_per_s=20.0).turn_to(200.0, 0.0)
        checks.append(("turn cap rejects 200 deg", False))
    except SystemExit:
        checks.append(("turn cap rejects 200 deg", True))

    try:
        YawController(go=False, deg_per_s=100.0)
        checks.append(("yaw speed cap rejects 100 dps", False))
    except SystemExit:
        checks.append(("yaw speed cap rejects 100 dps", True))

    y3 = FakeYaw()
    y3.turn_to(0.0, 45.0)
    checks.append(("negative delta is -45", y3.calls == [-45.0]))

    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    all_ok = all(c[1] for c in checks)
    print("selftest:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


def mode_yaw_calib(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="yaw-calib")
    ap.add_argument("--addr", default=DEFAULT_ADDR)
    ap.add_argument("--dps", type=float, default=10.0, help="commanded theta.vel (deg/s)")
    ap.add_argument("--dur", type=float, default=3.0, help="seconds")
    ap.add_argument("--go", action="store_true")
    args = ap.parse_args(argv)

    if args.dps > MAX_YAW_DPS:
        raise SystemExit(f"--dps {args.dps} 超过上限 {MAX_YAW_DPS}")

    if not args.go:
        print(f"[dry-run] 将发 theta.vel={args.dps} deg/s 持续 {args.dur}s"
              f"（理论 {args.dps * args.dur:.0f} deg）")
        print("确认后加 --go；跑完量实际转过的角度 A，则 deg_per_s = A / 时长。")
        return 0

    import zmq

    parsed = urlparse(args.addr)
    try:
        with socket.create_connection(
            (parsed.hostname or "127.0.0.1", parsed.port or 5555), timeout=1.0
        ):
            pass
    except OSError as exc:
        raise SystemExit(f"{args.addr} 没在监听（{exc}）") from exc

    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUSH)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(args.addr)
    time.sleep(0.15)
    move = json.dumps({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": args.dps})
    stop = json.dumps({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
    t0 = time.perf_counter()
    try:
        while time.perf_counter() - t0 < args.dur:
            sock.send_string(move)
            time.sleep(SEND_INTERVAL_S)
    finally:
        for _ in range(ZERO_FRAMES):
            try:
                sock.send_string(stop)
            except Exception:
                pass
            time.sleep(SEND_INTERVAL_S)
        sock.close(0)
        ctx.term()

    print(f"命令 {args.dps} deg/s x {args.dur}s = {args.dps * args.dur:.0f} deg")
    print(f"量出实际角度 A 后 deg_per_s = A / {args.dur}")
    return 0


def mode_scan(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="scan")
    ap.add_argument("--camera", required=True, help="by-id path")
    ap.add_argument("--step-deg", type=float, default=45.0)
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--deg-per-s", type=float, default=20.0, help="用 yaw-calib 测出来的值")
    ap.add_argument("--settle-s", type=float, default=0.8)
    ap.add_argument("--addr", default=DEFAULT_ADDR)
    ap.add_argument("--record", type=Path, default=None)
    ap.add_argument("--go", action="store_true")
    args = ap.parse_args(argv)

    angles = search_scan.build_scan_angles(args.step_deg, args.count)
    cam = CameraFrames(args.camera)
    yaw = YawController(args.addr, deg_per_s=args.deg_per_s, go=args.go)
    detector = make_vlm_detector() if args.go else search_scan.EmptyDetector()

    heading = {"deg": 0.0}
    shots = {"n": 0}

    def grab():
        frame = cam.read()
        shots["n"] += 1
        if args.record is not None and frame is not None:
            from PIL import Image

            args.record.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8)).save(
                args.record / f"heading_{shots['n']:02d}.jpg", quality=85)
        return frame

    def on_turn(target_deg):
        heading["deg"] = yaw.turn_to(target_deg, heading["deg"], settle_s=args.settle_s)

    try:
        if args.go:
            yaw.open()
        res = search_scan.run_scan(angles, detector, grab, on_turn=on_turn, verbose=True)
    finally:
        cam.close()
        if args.go:
            yaw.close()

    if res.found:
        c = res.candidate
        print(f"FOUND heading={c.angle_deg:+.0f} deg  conf={c.conf}  bbox={c.bbox}")
    else:
        print(f"NOT_FOUND swept={res.scanned_angles}")
    if args.record is not None:
        args.record.mkdir(parents=True, exist_ok=True)
        (args.record / "scan.json").write_text(json.dumps({
            "found": res.found,
            "candidate": None if res.candidate is None else {
                "angle_deg": res.candidate.angle_deg,
                "bbox": list(res.candidate.bbox),
                "conf": res.candidate.conf,
            },
            "scanned_angles": res.scanned_angles,
            "deg_per_s": args.deg_per_s,
            "sent_to_robot": bool(args.go),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if res.found else 1


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    table = {"selftest": mode_selftest, "yaw-calib": mode_yaw_calib, "scan": mode_scan}
    if cmd not in table:
        print(f"unknown: {cmd}")
        return 2
    return table[cmd](rest)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
