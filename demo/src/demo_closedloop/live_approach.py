#!/usr/bin/env python3
"""Live approach: camera -> tracker -> distance -> guard -> chassis velocity.

This is the loop that T04 needs.  It is written so that the *decision* part can be
tested without hardware, because the project's recurring failure mode is "code
looks done, never ran against reality".

Four ways to run it (in increasing risk):

    selftest                         # pure logic: does the loop stop in time?
    sim --start 1.20                 # closed-loop with a synthetic distance
    replay --sequence <dir> --init ...   # recorded frames through tracker+guard
    live --camera <by-id> --init ... --go   # REAL motion (needs lock + human OK)

Design constraints taken from the project's own history:

* The guard owns the stop decision (hysteresis + stale-data stop).  This module
  never computes its own stopping rule.
* Tracker loss -> distance None -> the guard decides (hold while fresh, else 0).
* ZMQ PUSH to a host that is not listening silently succeeds, so `live` probes
  port 5555 first and refuses if it is closed.
* Every exit path sends a burst of zero velocities.  No ACK exists anywhere in
  this stack, so "sent zero" is the only thing we can guarantee.
* Speed is capped at the guard's cruise speed (<= 0.12 m/s per S2).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

import approach_guard
import scope_tracker

DEFAULT_MODEL = Path(__file__).with_name("scope_range_model.json")
ZERO_FRAMES = 40
SEND_INTERVAL_S = 0.05  # 20 Hz; host watchdog is 1.5 s


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def load_model(path: Path) -> dict:
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("A_px_m", "setback_m"):
        if key not in m:
            raise SystemExit(f"model {path} missing {key}")
    return m


def width_to_distance(width_px: float, model: dict) -> float | None:
    """w = A / (d + s)  ->  d = A / w - s.  None if w is unusable."""
    if width_px is None or not np.isfinite(width_px) or width_px <= 1.0:
        return None
    return float(model["A_px_m"] / width_px - model["setback_m"])


def make_guard(stop_at_m: float, slow_at_m: float, cruise: float = 0.12,
               min_speed: float = 0.04) -> approach_guard.ApproachGuard:
    return approach_guard.ApproachGuard(
        approach_guard.GuardConfig(
            stop_at_m=float(stop_at_m),
            slow_at_m=float(max(slow_at_m, stop_at_m + 0.2)),
            cruise_speed_mps=float(cruise),
            min_speed_mps=float(min(min_speed, cruise)),
        )
    )


def vlm_norm_to_px(box, width: int, height: int):
    """0-1000 normalised VLM box -> pixel box.  Kept separate so it is testable."""
    if not box or len(box) != 4:
        return None
    x1, y1, x2, y2 = (float(v) for v in box)
    return (x1 * width / 1000.0, y1 * height / 1000.0, x2 * width / 1000.0, y2 * height / 1000.0)


def init_bbox_from_vlm(frame_gray, timeout_s: float = 120.0):
    """Ask the cloud VLM for the initial box (0-1000 normalised -> pixels).

    Slow (5-19 s measured) and needs VISION_API_* which only exists on the Pi,
    so this runs once at the start, never inside the control loop (D04).

    Returns (bbox_px_or_None, raw_reply).
    """
    import io

    from PIL import Image

    import vlm_boxes

    vlm_boxes.load_env(Path.home() / ".config/alohamini/vision.env")
    img = Image.fromarray(np.clip(frame_gray, 0, 255).astype(np.uint8)).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    out = vlm_boxes.call_vision(buf.getvalue())
    box = out.get("bbox") or out.get("bbox_2d") or out.get("box")
    h, w = frame_gray.shape[:2]
    return vlm_norm_to_px(box, w, h), out


# --------------------------------------------------------------------------
# frame sources
# --------------------------------------------------------------------------

class SequenceSource:
    """Reads a directory of .jpg frames (the recorded approach)."""

    def __init__(self, directory: Path) -> None:
        self.files = sorted(Path(directory).glob("*.jpg"))
        if not self.files:
            raise SystemExit(f"no .jpg in {directory}")
        self._i = 0

    def read(self):
        if self._i >= len(self.files):
            return None
        f = self.files[self._i]
        self._i += 1
        return scope_tracker.load_gray(f)

    def __len__(self) -> int:
        return len(self.files)


class CameraSource:
    """Reads frames from a V4L2 camera (by-id path, 640x480 MJPG)."""

    def __init__(self, device: str, warmup: int = 3) -> None:
        import cv2  # only needed for the live path

        self.cv2 = cv2
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera {device}")
        for _ in range(warmup):  # first frames are often dark/auto-exposing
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


class RecordingSource:
    """Wraps a frame source and saves every Nth frame as JPEG evidence.

    The project's rule is that a field session without a recording/number does
    not count, so a live run should archive itself by default rather than rely
    on someone remembering to screen-record.
    """

    def __init__(self, inner, out_dir: Path, every: int = 10) -> None:
        # `inner` may be a frame source object or a plain callable.
        self.inner = inner
        self._read = inner.read if hasattr(inner, "read") else inner
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.every = max(1, int(every))
        self.n = 0
        self.saved = 0

    def read(self):
        frame = self._read()
        if frame is not None:
            if self.n % self.every == 0:
                self._save(frame, self.n)
            self.n += 1
        return frame

    def _save(self, frame, idx: int) -> None:
        try:
            from PIL import Image

            arr = np.clip(frame, 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(self.out_dir / f"frame_{idx:05d}.jpg", quality=85)
            self.saved += 1
        except Exception as exc:  # never let evidence saving break the loop
            print(f"[record] 保存失败: {exc}", flush=True)

    def close(self) -> None:
        closer = getattr(self.inner, "close", None)
        if callable(closer):
            closer()


def write_run_json(res: LoopResult, path: Path, extra: dict | None = None) -> None:
    payload = {
        "steps": res.steps,
        "tracked": res.tracked,
        "stop_step": res.stop_step,
        "stop_distance_m": res.stop_distance_m,
        "min_distance_m": res.min_distance_m,
        "distance_start_m": res.distances[0] if res.distances else None,
        "distance_end_m": res.distances[-1] if res.distances else None,
        "speed_max_mps": max(res.speeds) if res.speeds else None,
        "reasons": sorted(set(res.reasons)),
        "distances": res.distances,
        "speeds": res.speeds,
    }
    if extra:
        payload.update(extra)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[record] run json -> {path}", flush=True)


# --------------------------------------------------------------------------
# velocity sinks
# --------------------------------------------------------------------------

class NullSink:
    """Collects what would have been sent (dry-run, replay, sim)."""

    def __init__(self) -> None:
        self.history: list[float] = []

    def send(self, speed_mps: float) -> None:
        self.history.append(float(speed_mps))


class ZmqSink:
    """Sends x.vel to the lekiwi host; always ends with a zero burst."""

    def __init__(self, addr: str = "tcp://127.0.0.1:5555") -> None:
        import socket
        from urllib.parse import urlparse

        parsed = urlparse(addr)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 5555
        try:
            with socket.create_connection((host, port), timeout=1.0):
                pass
        except OSError as exc:
            raise SystemExit(
                f"{addr} 没有监听（{exc}）。lekiwi_host 没起来，拒绝发送。"
            ) from exc

        import zmq

        self.zmq = zmq
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.PUSH)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(addr)
        time.sleep(0.15)
        self.history: list[float] = []

    def send(self, speed_mps: float) -> None:
        payload = json.dumps({"x.vel": float(speed_mps), "y.vel": 0.0, "theta.vel": 0.0})
        self.sock.send_string(payload)
        self.history.append(float(speed_mps))

    def close(self) -> None:
        stop = json.dumps({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
        sent = 0
        for _ in range(ZERO_FRAMES):
            try:
                self.sock.send_string(stop)
                sent += 1
            except Exception:
                pass
            time.sleep(SEND_INTERVAL_S)
        try:
            self.sock.close(0)
            self.ctx.term()
        except Exception:
            pass
        print(f"[sink] zero burst sent: {sent}/{ZERO_FRAMES}", flush=True)


# --------------------------------------------------------------------------
# the loop
# --------------------------------------------------------------------------

@dataclass
class LoopResult:
    steps: int = 0
    tracked: int = 0
    stop_step: int | None = None
    stop_distance_m: float | None = None
    min_distance_m: float | None = None
    distances: list[float] = field(default_factory=list)
    speeds: list[float] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


def run_loop(source, tracker, model: dict, guard, sink,
             realtime: bool = False, fps: float = 25.0,
             max_steps: int | None = None,
             zero_hold_steps: int = 20) -> LoopResult:
    """Drive tracker -> distance -> guard -> sink until the source runs dry.

    `realtime=True` paces the loop at `fps` (live camera); otherwise it runs as
    fast as possible (replay/sim).

    A live camera never runs dry, so the loop also ends once the guard has
    commanded zero for `zero_hold_steps` consecutive frames (that is the "we have
    stopped" signal).  Without this a live run would stream zeros forever.
    """
    res = LoopResult()
    period = 1.0 / fps if fps > 0 else 0.0
    t_next = time.monotonic()
    zeros = 0
    while True:
        if max_steps is not None and res.steps >= max_steps:
            break
        frame = source()
        if frame is None:
            break
        now = time.monotonic()

        if tracker.template is None:
            tracker.init_template(frame)
            rec = tracker.update(frame)
        else:
            rec = tracker.update(frame)

        dist = width_to_distance(rec.get("w"), model) if rec.get("found") else None
        speed = guard.update(dist, now_s=now, measured_at_s=now)

        sink.send(speed)
        res.steps += 1
        res.speeds.append(speed)
        res.reasons.append(guard.state.last_reason)
        zeros = zeros + 1 if speed == 0.0 else 0
        if dist is not None:
            res.tracked += 1
            res.distances.append(dist)
            res.min_distance_m = dist if res.min_distance_m is None else min(res.min_distance_m, dist)
            if res.stop_step is None and speed == 0.0 and res.steps > 5:
                res.stop_step = res.steps
                res.stop_distance_m = dist

        if zeros >= max(1, int(zero_hold_steps)) and res.steps > 5:
            break

        if realtime:
            t_next += period
            sleep_for = t_next - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                t_next = time.monotonic()
    return res


# --------------------------------------------------------------------------
# modes
# --------------------------------------------------------------------------

def mode_replay(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="replay")
    ap.add_argument("--sequence", required=True, type=Path)
    ap.add_argument("--init", nargs=4, type=float, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--stop-at", type=float, default=0.60)
    ap.add_argument("--slow-at", type=float, default=1.20)
    ap.add_argument("--fps", type=float, default=25.0)
    args = ap.parse_args(argv)

    model = load_model(args.model)
    src = SequenceSource(args.sequence)
    tracker = scope_tracker.ScopeTracker(tuple(args.init))
    sink = NullSink()
    guard = make_guard(args.stop_at, args.slow_at)
    res = run_loop(lambda: src.read(), tracker, model, guard, sink, realtime=False, fps=args.fps)

    if not res.distances:
        print("tracker never produced a distance")
        return 2
    print(f"frames {res.steps}  tracked {res.tracked}/{res.steps}")
    print(f"distance start {res.distances[0]:.2f} m  end {res.distances[-1]:.2f} m  "
          f"min {res.min_distance_m:.2f} m")
    if res.stop_step is not None:
        print(f"guard zeroed at step {res.stop_step} (distance {res.stop_distance_m:.2f} m)")
    else:
        print("guard never zeroed in this clip")
    print(f"speed profile: max {max(res.speeds):.3f}  mean {sum(res.speeds)/len(res.speeds):.3f} m/s")
    return 0 if res.stop_step is not None else 1


def mode_sim(argv: list[str]) -> int:
    """Software-in-the-loop: integrate a virtual robot toward the table edge."""
    ap = argparse.ArgumentParser(prog="sim")
    ap.add_argument("--start", type=float, default=1.20, help="initial distance to table edge (m)")
    ap.add_argument("--stop-at", type=float, default=0.60)
    ap.add_argument("--slow-at", type=float, default=1.20)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--dt", type=float, default=0.04)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--print-every", type=int, default=25)
    args = ap.parse_args(argv)

    model = load_model(args.model)
    guard = make_guard(args.stop_at, args.slow_at)
    sink = NullSink()
    d = float(args.start)
    t = 0.0
    for step in range(args.max_steps):
        width = model["A_px_m"] / (d + model["setback_m"])
        speed = guard.update(width_to_distance(width, model), now_s=t, measured_at_s=t)
        sink.send(speed)
        if step % args.print_every == 0:
            print(f"  t={t:5.2f}  d={d:5.3f}  w={width:6.1f}  v={speed:5.3f}  {guard.state.last_reason}")
        if speed == 0.0 and step > 5:
            break
        d = max(0.0, d - speed * args.dt)
        t += args.dt

    print(f"\nfinal distance {d:.3f} m after {step + 1} steps ({t:.2f} s)")
    ok = d >= args.stop_at - 0.02
    print("RESULT:", "PASS (stopped at/after the limit)" if ok else "FAIL (went closer than limit)")
    return 0 if ok else 1


def mode_selftest(argv: list[str]) -> int:
    checks: list[tuple[str, bool]] = []

    # distance model round-trip
    model = {"A_px_m": 171.24, "setback_m": 0.178}
    for d in (0.50, 0.70, 1.00, 1.20):
        w = model["A_px_m"] / (d + model["setback_m"])
        back = width_to_distance(w, model)
        checks.append((f"round-trip d={d}", abs(back - d) < 1e-9))

    # unusable widths -> None
    checks.append(("width 0 -> None", width_to_distance(0.0, model) is None))
    checks.append(("width nan -> None", width_to_distance(float("nan"), model) is None))

    # guard stops before the limit and does not creep
    guard = make_guard(stop_at_m=0.60, slow_at_m=1.20)
    t = 0.0
    d = 1.20
    speeds = []
    for _ in range(500):
        w = model["A_px_m"] / (d + model["setback_m"])
        v = guard.update(width_to_distance(w, model), now_s=t, measured_at_s=t)
        speeds.append(v)
        if v == 0.0 and t > 1.0:
            break
        d = max(0.0, d - v * 0.04)
        t += 0.04
    checks.append(("sim stops at or before stop_at", d >= 0.60 - 0.02))
    checks.append(("sim actually moved", d < 1.19))
    checks.append(("speed never above cruise", max(speeds) <= 0.12 + 1e-9))

    # a stale/None distance must produce zero speed, not "keep going"
    guard2 = make_guard(stop_at_m=0.60, slow_at_m=1.20)
    guard2.update(0.90, now_s=0.0, measured_at_s=0.0)
    stuck = guard2.update(None, now_s=5.0, measured_at_s=5.0)
    checks.append(("stale data -> zero speed", stuck == 0.0))

    # VLM normalised box -> pixels (640x480 frame)
    px = vlm_norm_to_px([425, 335, 610, 450], 640, 480)
    checks.append(("vlm box -> px", px is not None and abs(px[0] - 272.0) < 1e-6
                   and abs(px[3] - 216.0) < 1e-6))
    checks.append(("vlm bad box -> None", vlm_norm_to_px([1, 2, 3], 640, 480) is None))

    # evidence recorder saves frames and tolerates a missing closer
    import tempfile

    frames = [np.full((48, 64), 100 + i, dtype=np.float32) for i in range(5)]
    it = iter(frames)
    with tempfile.TemporaryDirectory() as td:
        rec = RecordingSource(lambda: next(it, None), Path(td), every=2)
        got = 0
        while rec.read() is not None:
            got += 1
        saved = list(Path(td).glob("frame_*.jpg"))
        checks.append(("recorder reads all frames", got == 5))
        checks.append(("recorder saves every 2nd frame", len(saved) == 3))

        res = LoopResult(steps=3, tracked=3, stop_step=2, stop_distance_m=0.6,
                         min_distance_m=0.6, distances=[1.2, 0.9, 0.6], speeds=[0.12, 0.08, 0.0],
                         reasons=["cruise", "ramp", "at_stop"])
        write_run_json(res, Path(td) / "run.json")
        payload = json.loads((Path(td) / "run.json").read_text(encoding="utf-8"))
        checks.append(("run.json stop recorded", payload["stop_distance_m"] == 0.6))

    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    all_ok = all(c[1] for c in checks)
    print("selftest:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


def mode_live(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="live")
    ap.add_argument("--camera", required=True, help="by-id path, e.g. /dev/v4l/by-id/usb-170428-...-index0")
    ap.add_argument("--init", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"),
                    help="初始目标框（像素）。与 --init-from-vlm 二选一")
    ap.add_argument("--init-from-vlm", action="store_true",
                    help="用云端 VLM 从当前帧自动取初始框（慢 5-19 s，需 Pi 上的 vision.env）")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--stop-at", type=float, default=0.60)
    ap.add_argument("--slow-at", type=float, default=1.20)
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--addr", default="tcp://127.0.0.1:5555")
    ap.add_argument("--record", type=Path, default=None,
                    help="把每 N 帧存成 JPEG + 结束时写 run.json（证据存档）")
    ap.add_argument("--record-every", type=int, default=10)
    ap.add_argument("--go", action="store_true", help="真的发速度；不加则只打印不发送")
    args = ap.parse_args(argv)

    if args.init is None and not args.init_from_vlm:
        ap.error("需要 --init X0 Y0 X1 Y1 或 --init-from-vlm")

    model = load_model(args.model)
    src = CameraSource(args.camera)
    if args.record is not None:
        src = RecordingSource(src, args.record, args.record_every)
        print(f"[record] 帧存到 {args.record}（每 {args.record_every} 帧一张）", flush=True)

    init = tuple(args.init) if args.init is not None else None
    if init is None:
        # The cloud VLM times out often enough that a single attempt is a coin
        # flip (observed 2026-12-01/02).  Retry a few times with a shorter
        # per-call timeout so a stall costs 40 s, not 2 min.
        import os as _os

        _os.environ.setdefault("VISION_API_TIMEOUT", "60")
        last_exc = None
        frame = src.read()
        if frame is None:
            print("抓帧失败，无法取初始框")
            src.close()
            return 2
        for attempt in range(1, 4):
            try:
                print(f"[init] 向 VLM 请求初始框（第 {attempt}/3 次，超时 60 s）...", flush=True)
                box, raw = init_bbox_from_vlm(frame)
                break
            except Exception as exc:  # timeout / network / bad JSON
                last_exc = exc
                print(f"[init] 第 {attempt} 次失败: {type(exc).__name__}: {exc}", flush=True)
                box, raw = None, None
        else:
            print(f"VLM 连续 3 次失败，放弃（最后一次: {last_exc}）")
            src.close()
            return 2
        if box is None:
            print(f"VLM 没给出可用框: {json.dumps(raw, ensure_ascii=False)[:200]}")
            src.close()
            return 2
        init = box
        print(f"[init] VLM 框 px={tuple(round(v) for v in box)}  "
              f"w={box[2] - box[0]:.0f}px  raw_conf={raw.get('confidence')}")
        if not raw.get("found", True):
            print("VLM 说没找到示波器，但仍给了框；请人工确认是否继续")

    tracker = scope_tracker.ScopeTracker(tuple(init))
    guard = make_guard(args.stop_at, args.slow_at)

    if args.go:
        # 进入这里的先决条件：locks/robot.lock + 人类当次许可。代码无法验证前者，
        # 所以只做能力检查（host 在不在听），行为检查交给流程。
        sink = ZmqSink(args.addr)
    else:
        sink = NullSink()
        print("[dry-run] 不发送速度。确认后加 --go。")

    res = LoopResult()
    try:
        res = run_loop(lambda: src.read(), tracker, model, guard, sink,
                       realtime=True, fps=args.fps, max_steps=args.max_steps)
    finally:
        src.close()
        if isinstance(sink, ZmqSink):
            sink.close()

    print(f"steps {res.steps}  tracked {res.tracked}")
    if res.distances:
        print(f"distance start {res.distances[0]:.2f}  min {res.min_distance_m:.2f} m")
    if res.stop_step is not None:
        print(f"guard zeroed at step {res.stop_step} (distance {res.stop_distance_m:.2f} m)")
    else:
        print("guard never zeroed")

    if args.record is not None:
        write_run_json(res, args.record / "run.json", extra={
            "camera": args.camera, "init": list(init), "stop_at_m": args.stop_at,
            "slow_at_m": args.slow_at, "fps": args.fps, "sent_to_robot": bool(args.go),
        })
    return 0


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    return {
        "selftest": mode_selftest,
        "sim": mode_sim,
        "replay": mode_replay,
        "live": mode_live,
    }[cmd](rest) if cmd in {"selftest", "sim", "replay", "live"} else (print(f"unknown: {cmd}") or 2)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
