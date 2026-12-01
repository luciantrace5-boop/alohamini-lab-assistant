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
    """Open-loop in-place turns through the lekiwi host ZMQ command socket.

    Two different rates matter and must NOT be conflated (learned on hardware
    2026-12-01: commanding 10 deg/s produced only 6.11 deg/s of real rotation):

        cmd_dps     -- the theta.vel value we send, in deg/s
        actual_dps  -- how fast the robot really turns at that command

    The turn duration uses `actual_dps`; the payload uses `cmd_dps`.
    """

    def __init__(self, addr: str = DEFAULT_ADDR, cmd_dps: float = 10.0,
                 actual_dps: float = 10.0, go: bool = False) -> None:
        if cmd_dps <= 0 or actual_dps <= 0:
            raise SystemExit("cmd_dps and actual_dps must be positive (measure with yaw-calib)")
        if cmd_dps > MAX_YAW_DPS:
            raise SystemExit(f"cmd_dps {cmd_dps} > cap {MAX_YAW_DPS}")
        self.addr = addr
        self.cmd_dps = float(cmd_dps)
        self.actual_dps = float(actual_dps)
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
        duration = abs(delta) / self.actual_dps
        if not self.go:
            print(f"  [dry-run] 从 {current_heading_deg:+.0f} 转到 {target_heading_deg:+.0f}"
                  f"（{'左' if sign > 0 else '右'} {abs(delta):.0f} deg，"
                  f"命令 {self.cmd_dps:g} deg/s 持续 {duration:.2f}s）")
            return float(target_heading_deg)

        # Fresh socket per turn.  Reusing one PUSH socket across turns was observed
        # to stop working after the first turn on the real robot (2026-12-01),
        # while a fresh connection always turned.  Cheap and reliable.
        import zmq

        ctx = zmq.Context()
        sock = ctx.socket(zmq.PUSH)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(self.addr)
        time.sleep(0.2)

        payload = json.dumps({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": sign * self.cmd_dps})
        stop = json.dumps({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
        t0 = time.perf_counter()
        try:
            while time.perf_counter() - t0 < duration:
                sock.send_string(payload)
                self.sent_frames += 1
                time.sleep(SEND_INTERVAL_S)
        finally:
            for _ in range(10):
                try:
                    sock.send_string(stop)
                except Exception:
                    pass
                time.sleep(SEND_INTERVAL_S)
            try:
                sock.close(0)
                ctx.term()
            except Exception:
                pass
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
            super().__init__(go=True, cmd_dps=10.0, actual_dps=10.0)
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
        YawController(go=False, cmd_dps=10.0).turn_to(200.0, 0.0)
        checks.append(("turn cap rejects 200 deg", False))
    except SystemExit:
        checks.append(("turn cap rejects 200 deg", True))

    try:
        YawController(go=False, cmd_dps=100.0)
        checks.append(("yaw command cap rejects 100 dps", False))
    except SystemExit:
        checks.append(("yaw command cap rejects 100 dps", True))

    # duration must use actual_dps, not cmd_dps
    slow = YawController(go=False, cmd_dps=10.0, actual_dps=5.0)
    checks.append(("cmd/actual are separate", slow.cmd_dps == 10.0 and slow.actual_dps == 5.0))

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
    ap.add_argument("--deg-per-s", type=float, default=None,
                    help="(兼容旧参数) 同时当作 cmd 和 actual 速率")
    ap.add_argument("--cmd-dps", type=float, default=10.0, help="命令的 theta.vel (deg/s)")
    ap.add_argument("--actual-dps", type=float, default=6.1,
                    help="用 yaw-calib 量出的真实转速（2026-12-01 实测：命令 10 -> 实际 6.11）")
    ap.add_argument("--settle-s", type=float, default=0.8)
    ap.add_argument("--addr", default=DEFAULT_ADDR)
    ap.add_argument("--record", type=Path, default=None)
    ap.add_argument("--survey", action="store_true",
                    help="不因命中而停止：扫完全部档位并记录每档的检测结果（空间分析用）")
    ap.add_argument("--no-vlm", action="store_true",
                    help="只转+抓帧存图，不调用云端 VLM。之后可离线对图片跑识别（避开 VLM 超时）")
    ap.add_argument("--go", action="store_true")
    args = ap.parse_args(argv)

    angles = search_scan.build_scan_angles(args.step_deg, args.count)
    cam = CameraFrames(args.camera)
    cmd_dps = args.deg_per_s if args.deg_per_s is not None else args.cmd_dps
    actual_dps = args.deg_per_s if args.deg_per_s is not None else args.actual_dps
    yaw = YawController(args.addr, cmd_dps=cmd_dps, actual_dps=actual_dps, go=args.go)
    if args.no_vlm:
        detector = search_scan.EmptyDetector()
    elif args.go:
        detector = make_vlm_detector()
    else:
        detector = search_scan.EmptyDetector()

    heading = {"deg": 0.0}
    shots = {"n": 0}
    survey_rows: list[dict] = []

    class _SurveyRecorder:
        """Wraps a detector: records every answer, always reports "not found"
        so the sweep does not stop early."""

        def __init__(self, inner):
            self.inner = inner

        def detect(self, frame):
            try:
                det = self.inner.detect(frame)
            except Exception as exc:  # VLM timeout / API error must not kill the sweep
                survey_rows.append({
                    "heading_deg": heading["deg"], "found": False, "conf": None,
                    "bbox": None, "bearing_deg": None, "error": f"{type(exc).__name__}: {exc}",
                })
                print(f"  [warn] VLM 失败: {type(exc).__name__}", flush=True)
                return search_scan.Detection(False, meta={"error": str(exc)})
            row = {
                "heading_deg": None,          # filled below by the caller context
                "found": bool(det.found),
                "conf": det.conf,
                "bbox": None if det.bbox is None else [float(v) for v in det.bbox],
                "bearing_deg": None,
            }
            if det.found and det.bbox is not None:
                cx = (det.bbox[0] + det.bbox[2]) / 2.0
                import math as _m
                off = (cx - 320.0) / 320.0
                row["bearing_deg"] = -_m.degrees(_m.atan(off * _m.tan(_m.radians(30.0))))
            row["heading_deg"] = heading["deg"]
            survey_rows.append(row)
            return search_scan.Detection(False, conf=det.conf, meta={"survey": True})

    if args.survey:
        detector = _SurveyRecorder(detector)

    def grab():
        # V4L2/OpenCV keeps a small queue of frames.  Right after a turn the next
        # read() still returns a pre-turn frame (observed on hardware 2026-12-01:
        # a 4-step sweep produced four identical images).  Drain a few frames so
        # the one we keep is post-turn.
        frame = cam.read()
        for _ in range(5):
            nxt = cam.read()
            if nxt is not None:
                frame = nxt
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

    if args.survey:
        print("\n=== 空间扫描结果（每档）===")
        hits = []
        for row in survey_rows:
            tag = (f"HIT conf={row['conf']} bbox={row['bbox']} "
                   f"bearing={row['bearing_deg']:+.1f}deg"
                   if row["found"] else "-")
            print(f"  heading {row['heading_deg']:+6.1f} deg : {tag}")
            if row["found"]:
                hits.append(row)
        print(f"\n命中 {len(hits)}/{len(survey_rows)} 档")
    if args.record is not None:
        args.record.mkdir(parents=True, exist_ok=True)
        payload = {
            "found": res.found,
            "candidate": None if res.candidate is None else {
                "angle_deg": res.candidate.angle_deg,
                "bbox": list(res.candidate.bbox),
                "conf": res.candidate.conf,
            },
            "scanned_angles": res.scanned_angles,
            "cmd_dps": cmd_dps,
            "actual_dps": actual_dps,
            "sent_to_robot": bool(args.go),
        }
        if args.survey:
            payload["survey"] = survey_rows
        (args.record / "scan.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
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
