#!/usr/bin/env python3
"""Live end-to-end demo: search -> align -> approach -> confirm, on real hardware.

`demo_sequence.py` already contains the orchestration (stages + retry + timing)
and was validated in simulation.  This file supplies the missing piece: a
`LiveEnv` that implements exactly the same small interface with the real camera,
the real chassis (ZMQ) and the real VLM.

    python demo_live.py selftest          # wiring checks, no hardware
    python demo_live.py run --go          # the actual demo (needs lock + permission)
    python demo_live.py run               # dry-run: prints what it would do

Interface consumed by demo_sequence.run_demo(env):
    now() grab() detect_scope() measure_width() width_to_distance()
    turn_by(delta, settle_s) forward(speed) tick() point(bearing)

Safety:
  * `--go` is required for any motion; without it the chassis commands are dropped
    and only the perception/decision path runs.
  * Port 5555 must be listening or we refuse to start.
  * Every exit path sends a zero burst.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

import demo_sequence
import live_approach
import live_scan
import search_scan

DEFAULT_CAMERA = "/dev/v4l/by-id/usb-170428-_Integrated_Webcam_HD-video-index0"
DEFAULT_MODEL = Path(__file__).with_name("scope_range_model.json")
LOOP_DT = 0.05  # 20 Hz control loop
MAX_TRAVEL_M = 2.50      # SAFETY: hard cap on forward travel in ONE run.  A 2.5 m
                         # start needs ~1.9 m; the old 4.0 m allowed the robot to
                         # keep going 2.5 m on a drifting track (2026-12-04 PM).
TRACKER_MIN_CONF = 0.20  # gradient-NCC confidence floor; see _init_tracker note
SMALL_TARGET_PX = 55.0   # below this width a low-confidence match is not trusted
SMALL_TARGET_CONF = 0.35 # (at 3.6 m the target is ~45 px and 0.20 let the tracker
                         #  drift onto the background instead of reporting loss)
MAX_BEARING_DEG = 20.0   # SAFETY: target drifting this far off-centre means stop
WIDTH_DROP_RATIO = 0.75  # SAFETY: a 25% width drop means we are following the wrong
                         # thing.  Tuned between two real failures: 0.85 false-stopped
                         # on a turn (69->57 px = 17%), while 0.65 let a genuine drift
                         # through and the arm touched a table (2026-12-04 PM).


class LiveEnv:
    """demo_sequence's environment interface, backed by real hardware."""

    def __init__(self, camera: str = DEFAULT_CAMERA, addr: str = "tcp://127.0.0.1:5555",
                 cmd_dps: float = 30.0, actual_dps: float = 23.75,
                 go: bool = False, record_dir: Path | None = None,
                 model: dict | None = None, detector: str = "vlm",
                 template_path: Path | None = None) -> None:
        self.go = bool(go)
        self.record_dir = Path(record_dir) if record_dir else None
        if self.record_dir:
            self.record_dir.mkdir(parents=True, exist_ok=True)
        self.model = model or json.loads(DEFAULT_MODEL.read_text(encoding="utf-8"))
        # "template" = local specific-object matcher (fast, no false positives on
        # other instruments); "vlm" = the cloud service (slow, ambiguous).
        self.detector = detector
        self._scope_tpl = None
        self._template_path = (Path(template_path) if template_path
                               else Path(__file__).with_name("scope_template.png"))
        self._template_meta = None

        self.cam = live_scan.CameraFrames(camera)
        self.yaw = live_scan.YawController(addr, cmd_dps=cmd_dps,
                                           actual_dps=actual_dps, go=self.go)
        self.tracker = None       # created on first successful detection
        self._last_bbox = None
        self._last_frame = None
        self._misses = 0
        self._next_spread = 0.04   # widened for one frame after a coarse drive step
        self._travel_m = 0.0      # SAFETY: integrated forward distance this approach
        self._max_width = 0.0     # SAFETY: widest target seen (must keep growing)
        # Number of measurements since the tracker was (re)initialised.  The first
        # few are a transient: the tracker starts from the VLM's box and settles
        # onto its own template, which measured as a 192->86 px "drop" and tripped
        # the growth gate (2026-12-04 PM).
        self._meas_since_init = 0
        self._budget_warned = False
        self._sock = None
        self._ctx = None
        self._addr = addr
        self._t0 = time.monotonic()
        self._shot = 0
        self.vlm_calls = 0
        self.vlm_failures = 0
        self.vlm_time_s = 0.0
        self.reanchors = 0

        if self.go:
            self._open_zmq()

    # -- plumbing --------------------------------------------------------
    def _open_zmq(self) -> None:
        parsed = urlparse(self._addr)
        try:
            with socket.create_connection(
                (parsed.hostname or "127.0.0.1", parsed.port or 5555), timeout=1.0
            ):
                pass
        except OSError as exc:
            raise SystemExit(f"{self._addr} 没在监听（{exc}）。host 没起来，拒绝运动。") from exc
        import zmq

        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.PUSH)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.connect(self._addr)
        time.sleep(0.15)

    def close(self) -> None:
        try:
            self.cam.close()
        except Exception:
            pass
        if self._sock is not None:
            stop = json.dumps({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
            for _ in range(40):
                try:
                    self._sock.send_string(stop)
                except Exception:
                    pass
                time.sleep(0.05)
            try:
                self._sock.close(0)
                self._ctx.term()
            except Exception:
                pass
            print("[live] zero burst sent", flush=True)

    # -- clock -----------------------------------------------------------
    def now(self) -> float:
        return time.monotonic() - self._t0

    def tick(self) -> None:
        time.sleep(LOOP_DT)

    # -- perception ------------------------------------------------------
    def grab(self):
        frame = self.cam.read()
        for _ in range(5):  # drain the V4L2 queue: post-turn frames only
            nxt = self.cam.read()
            if nxt is not None:
                frame = nxt
        if frame is not None and self.record_dir is not None:
            try:
                from PIL import Image

                self._shot += 1
                Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8)).save(
                    self.record_dir / f"shot_{self._shot:03d}.jpg", quality=85)
            except Exception:
                pass
        return frame

    def _load_scope_template(self):
        """Load the specific-instrument template + its range fit (once)."""
        if self._scope_tpl is not None:
            return self._scope_tpl
        import scope_finder
        from scope_tracker import load_gray

        png = self._template_path
        meta_path = png.with_suffix(".json")
        if not png.exists() or not meta_path.exists():
            print(f"  [tpl] 模板缺失：{png}", flush=True)
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        tpl = scope_finder.Template(load_gray(png), self._template_meta_box(meta))
        self._scope_tpl = tpl
        self._template_meta = meta
        return tpl

    @staticmethod
    def _template_meta_box(meta: dict):
        # the saved PNG is already the cropped patch, so its box is the full image
        h, w = meta["ref_h"], meta["ref_w"]
        return (0.0, 0.0, float(w), float(h))

    def _detect_scope_template(self, frame):
        """Local specific-object detection: fast and no false positives on other
        instruments (the exact failure mode of the cloud VLM on 2026-12-04)."""
        import scope_finder
        from scope_tracker import _grad

        tpl = self._load_scope_template()
        if tpl is None:
            return False, None, 0.0
        t0 = time.monotonic()
        cands = scope_finder.find(_grad(frame.astype(np.float32)), tpl,
                                  scales=scope_finder.default_scales(2.6, 13, 0.30),
                                  min_score=0.38)
        self.vlm_time_s += time.monotonic() - t0
        if not cands:
            return False, None, 0.0
        c = cands[0]
        self._last_bearing = -math.degrees(math.atan(
            (c["cx"] - demo_sequence.IMAGE_W / 2.0) / self._focal_px()))
        return True, tuple(c["box"]), float(c["score"])

    def _focal_px(self):
        return (demo_sequence.IMAGE_W / 2.0) / math.tan(math.radians(demo_sequence.FOV_DEG / 2.0))

    def detect_scope(self, fast: bool = False):
        """Find the instrument.  Dispatches to the configured detector.

        `fast=True` is for the search sweep: one attempt with a short timeout.
        A slow cloud call there is just "no answer in this direction", and
        retrying doubles a pause that a viewer reads as the robot being frozen
        (measured 2026-12-04 PM: 63-97 s per heading with retries).  The final
        confirmation keeps the patient path.
        """
        frame = self.grab()
        if frame is None:
            return False, None, 0.0
        if self.detector == "template":
            return self._detect_scope_template(frame)
        return self._detect_scope_vlm(frame, fast=fast)

    def _detect_scope_vlm(self, frame, fast: bool = False):
        self.vlm_calls += 1
        # The cloud VLM times out on roughly 1 in 5 calls; a single failure must
        # not abort an attempt (two attempts were lost this way on 2026-12-03).
        import io

        from PIL import Image

        import vlm_boxes

        vlm_boxes.load_env(Path.home() / ".config/alohamini/vision.env")
        img = Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8)).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        jpeg = buf.getvalue()

        out = None
        px = None
        _t_vlm = time.monotonic()
        # fast (search sweep): short timeout, but still ONE retry -- without the
        # retry a single slow answer skipped that whole direction and the robot
        # completed a full circle without ever seeing the target (2026-12-04 PM).
        # 12 s x 2 keeps a heading under ~25 s instead of the old 50 s.
        attempts = 2
        timeout_s = 12.0 if fast else None          # None -> VISION_API_TIMEOUT (25 s)
        for attempt in range(1, attempts + 1):
            try:
                out = vlm_boxes.call_vision(jpeg, timeout_s=timeout_s)
            except Exception as exc:
                print(f"  [vlm] 第 {attempt}/{attempts} 次失败: {type(exc).__name__}", flush=True)
                if attempt == attempts:
                    self.vlm_failures += 1
                    self.vlm_time_s += time.monotonic() - _t_vlm
                    return False, None, 0.0
                continue
            box = out.get("bbox") or out.get("bbox_2d") or out.get("box")
            px = live_approach.vlm_norm_to_px(box, demo_sequence.IMAGE_W, demo_sequence.IMAGE_H)
            # "found: true" with no usable box is a wasted answer, not a detection.
            # It was silently skipping the CORRECT heading on 2026-12-04 PM (the
            # robot then rotated past the real instrument and locked onto another
            # one), so treat it as a retryable failure.
            if bool(out.get("found")) and px is None:
                print(f"  [vlm] 第 {attempt}/{attempts} 次：found=true 但无可用框，重试", flush=True)
                if attempt == attempts:
                    self.vlm_failures += 1
                    self.vlm_time_s += time.monotonic() - _t_vlm
                    return False, None, 0.0
                continue
            break
        self.vlm_time_s += time.monotonic() - _t_vlm
        if out is None:
            return False, None, 0.0
        conf = out.get("confidence")
        found = bool(out.get("found"))
        if px is not None:
            # bbox from the VLM can be present even when "found" is false
            # (observed 2026-12-01); treat a box as an admission it saw it.
            found = True
            self._last_bbox = px
            self._last_frame = frame   # template MUST come from the same frame
        return found, px, conf

    def measure_width(self, min_spread: float = 0.04, check_growth: bool = True):
        # SAFETY: once the travel budget is spent, report "no measurement" so the
        # approach guard zeroes and the loop ends.  Without this the robot keeps
        # driving as long as the guard believes it is still far away.
        if self._travel_m >= MAX_TRAVEL_M:
            if not self._budget_warned:
                print(f"  [safety] 已前进 {self._travel_m:.2f} m，达到上限 {MAX_TRAVEL_M} m，停止", flush=True)
                self._budget_warned = True
            return None

        frame = self.grab()
        if frame is None:
            return None
        # The tracker needs (a) a box and (b) the exact frame that box came from,
        # otherwise the template is cropped from the wrong view and never matches
        # (observed 2026-12-02: approach stage measured nothing for a whole run).
        if self.tracker is None:
            if not self._init_tracker():
                return None
        rec = self.tracker.update(frame, scale_spread=max(self._next_spread, min_spread))
        self._next_spread = 0.04
        if rec.get("found"):
            self._misses = 0
            # SAFETY: the target must stay near the image centre; if the tracker
            # latched onto something else the box drifts sideways and we must stop
            # rather than drive toward whatever that is.
            box = rec.get("box")
            if box is not None:
                cx = (float(box[0]) + float(box[2])) / 2.0
                f = (demo_sequence.IMAGE_W / 2.0) / math.tan(math.radians(demo_sequence.FOV_DEG / 2.0))
                bearing = -math.degrees(math.atan((cx - demo_sequence.IMAGE_W / 2.0) / f))
                self._last_bearing = bearing
                if abs(bearing) > MAX_BEARING_DEG:
                    print(f"  [safety] 目标偏离 {bearing:+.0f} deg > {MAX_BEARING_DEG:.0f}，停止", flush=True)
                    return None
            else:
                self._last_bearing = None
            w = rec.get("w")
            if w is not None:
                # Small + low-confidence = do NOT trust it.  The relaxed min_conf
                # (0.20) is only safe once the target is big enough to be
                # unambiguous; at 3.6 m it made the tracker drift silently.
                conf = float(rec.get("conf") or 0.0)
                if float(w) < SMALL_TARGET_PX and conf < SMALL_TARGET_CONF:
                    print(f"  [safety] 小目标({w:.0f}px)且置信度低({conf:.2f})，判为不可信", flush=True)
                    return None
                # SAFETY: while driving straight forward the target must grow.  A
                # shrinking box means we are following the wrong thing (or moving
                # away).  This is disabled while servoing (turning + driving),
                # because a turn legitimately changes the apparent width: the gate
                # fired at width 69->57 px mid-coarse on 2026-12-04 and aborted a
                # run that was on target.
                self._meas_since_init += 1
                if (check_growth and self._meas_since_init > 3
                        and self._max_width > 0
                        and w < self._max_width * WIDTH_DROP_RATIO):
                    print(f"  [safety] 目标宽度从 {self._max_width:.0f}px 掉到 {w:.0f}px，停止", flush=True)
                    return None
                self._max_width = max(self._max_width, float(w))
            return w
        # Self-heal: a bad template (e.g. shifted box after a turn) never recovers
        # on its own, so re-anchor from a fresh VLM detection after a few misses.
        self._misses = getattr(self, "_misses", 0) + 1
        if self._misses >= 3:
            print(f"  [track] 连续丢失 {self._misses} 帧，用 VLM 重新锚定", flush=True)
            self._misses = 0
            self.reanchors += 1
            found, _bbox, _conf = self.detect_scope()
            if found:
                self.tracker = None
                if self._init_tracker():
                    rec2 = self.tracker.update(self._last_frame)
                    return rec2.get("w") if rec2.get("found") else None
        return None

    def drive_m(self, meters: float, settle_s: float = 0.6) -> float:
        """Open-loop drive forward `meters` (0.12 m/s, ~1 cm per 30 cm accuracy).

        Used by the coarse phase of a far approach, where per-frame distance
        estimates are biased and we only need to get closer.
        """
        meters = float(meters)
        if meters <= 0 or self._sock is None:
            return 0.0
        cmd = 0.12
        duration = meters / cmd
        t0 = time.monotonic()
        while time.monotonic() - t0 < duration:
            self._sock.send_string(json.dumps({"x.vel": cmd, "y.vel": 0.0, "theta.vel": 0.0}))
            self._travel_m += cmd * LOOP_DT
            time.sleep(LOOP_DT)
        for _ in range(20):
            self._sock.send_string(json.dumps({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}))
            time.sleep(LOOP_DT)
        time.sleep(settle_s)
        # The apparent scale just jumped (we moved `meters` closer): widen the
        # scale search for the next tracker frame so it re-locks immediately
        # instead of declaring "lost" and forcing a 5-20 s VLM re-anchor.
        self._next_spread = 0.30
        return meters

    def _init_tracker(self) -> bool:
        bbox = getattr(self, "_last_bbox", None)
        tpl_frame = getattr(self, "_last_frame", None)
        if bbox is None or tpl_frame is None:
            return False
        import scope_tracker

        # min_conf 0.45 (the tracker default) is far too strict for real scenes:
        # gradient-NCC scores here are 0.3-0.5, so the tracker declared "lost" at
        # width 117 px and every later step needed a 5-20 s VLM re-anchor.
        # Replaying recorded frames (2026-12-04) showed 0.20 keeps the box on the
        # instrument all the way to 222 px -- verified visually.
        self.tracker = scope_tracker.ScopeTracker(
            tuple(float(v) for v in bbox), min_conf=TRACKER_MIN_CONF)
        if not self.tracker.init_template(tpl_frame):
            self.tracker = None
            return False
        # fresh tracker -> the growth gate must let it settle first
        self._meas_since_init = 0
        self._max_width = 0.0
        return True

    def width_to_distance(self, width_px):
        return live_approach.width_to_distance(width_px, self.model)

    # -- actuation -------------------------------------------------------
    def turn_by(self, delta_deg: float, settle_s: float = 0.0) -> float:
        self.yaw.turn_to(float(delta_deg), 0.0, settle_s=settle_s)
        # The align stage turned the robot so the target should now be centred.
        # Re-anchor the template here instead of relying on a second VLM call
        # (which fails often and would leave us with a pre-turn template frame —
        # the reason the approach stage measured nothing on 2026-12-02).
        bbox = getattr(self, "_last_bbox", None)
        if bbox is not None:
            cx = (float(bbox[0]) + float(bbox[2])) / 2.0
            w = float(bbox[2]) - float(bbox[0])
            h = float(bbox[3]) - float(bbox[1])
            # rotate the box centre by the turn, in image space
            f = (demo_sequence.IMAGE_W / 2.0) / math.tan(math.radians(demo_sequence.FOV_DEG / 2.0))
            psi = math.atan((cx - demo_sequence.IMAGE_W / 2.0) / f)
            # turning left (+delta) moves objects right in the image
            new_cx = demo_sequence.IMAGE_W / 2.0 + f * math.tan(
                psi + math.radians(float(delta_deg)))
            new_cx = max(w / 2.0, min(demo_sequence.IMAGE_W - w / 2.0, new_cx))
            cy = (float(bbox[1]) + float(bbox[3])) / 2.0
            self._last_bbox = (new_cx - w / 2.0, cy - h / 2.0, new_cx + w / 2.0, cy + h / 2.0)
            fresh = self.grab()
            if fresh is not None:
                self._last_frame = fresh
            self.tracker = None  # force re-init from the shifted box
        return float(delta_deg)

    def forward(self, speed_mps: float) -> None:
        v = float(speed_mps)
        # SAFETY: hard cap on how far this approach may travel.
        if v > 0 and self._travel_m >= MAX_TRAVEL_M:
            v = 0.0
        if self._sock is None:
            return
        if v > 0:
            self._travel_m += v * LOOP_DT
        payload = json.dumps({"x.vel": v, "y.vel": 0.0, "theta.vel": 0.0})
        self._sock.send_string(payload)

    @property
    def travel_m(self) -> float:
        return self._travel_m

    def last_bearing(self):
        """Bearing of the most recently tracked box, or None."""
        return getattr(self, "_last_bearing", None)

    def point(self, bearing_deg: float) -> None:
        # Arm pointing is out of the required scope (DECISIONS D17). The base is
        # already aligned by the align stage, so this is a placeholder hook.
        print(f"  [point] 底座已对准目标方位（{bearing_deg:+.1f} deg）；手臂指向为加分项，未启用",
              flush=True)


def ensure_tracker(env: LiveEnv, init_bbox) -> None:
    import scope_tracker

    env.tracker = scope_tracker.ScopeTracker(tuple(float(v) for v in init_bbox))


def mode_selftest(argv: list[str]) -> int:
    checks: list[tuple[str, bool]] = []
    checks.append(("demo_sequence exposes run_demo", hasattr(demo_sequence, "run_demo")))
    checks.append(("live_scan has YawController", hasattr(live_scan, "YawController")))
    checks.append(("live_approach has vlm_norm_to_px", hasattr(live_approach, "vlm_norm_to_px")))
    model = json.loads(DEFAULT_MODEL.read_text(encoding="utf-8"))
    d = live_approach.width_to_distance(122.0, model)
    checks.append(("122 px -> about 1.20 m", abs(d - 1.20) < 0.03))
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    ok = all(c[1] for c in checks)
    print("selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def mode_run(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="run")
    ap.add_argument("--camera", default=DEFAULT_CAMERA)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--stop-at", type=float, default=0.60)
    ap.add_argument("--step-deg", type=float, default=90.0)
    ap.add_argument("--count", type=int, default=4)
    ap.add_argument("--cmd-dps", type=float, default=30.0)
    ap.add_argument("--actual-dps", type=float, default=23.75)
    ap.add_argument("--record", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--allow-far", action="store_true",
                    help="允许远距离（>1.5 m）自主接近：先正对校正，再小步粗接近")
    ap.add_argument("--square-tol", type=float, default=2.0,
                    help="正对桌沿的容差（度）")
    ap.add_argument("--stop-width", type=float, default=0.0,
                    help="宽度阈值停车（像素）；>0 时用它代替米制距离（D19）")
    ap.add_argument("--no-search", action="store_true",
                    help="不转向搜索：只在当前方向检测（最多重试3次）")
    ap.add_argument("--detector", default="vlm", choices=["vlm", "template"],
                    help="检测后端：vlm=云端；template=本地目标模板")
    args = ap.parse_args(argv)

    if not args.go:
        print("[dry-run] 不加 --go 不会动。确认锁 + 人类许可后加 --go。")
        print(f"  计划: 搜索 {args.count} 档 x {args.step_deg:.0f}°，然后对齐 + 接近到 {args.stop_at} m")
        print(f"  转向参数: cmd {args.cmd_dps} deg/s, actual {args.actual_dps} deg/s")

    model = json.loads(DEFAULT_MODEL.read_text(encoding="utf-8"))
    env = LiveEnv(camera=args.camera, cmd_dps=args.cmd_dps, actual_dps=args.actual_dps,
                  go=args.go, record_dir=args.record, model=model,
                  detector=args.detector)
    cfg = demo_sequence.DemoConfig(stop_at_m=args.stop_at, step_deg=args.step_deg,
                                   count=args.count,
                                   allow_far_approach=bool(args.allow_far),
                                   square_tol_deg=args.square_tol,
                                   stop_width_px=float(args.stop_width),
                                   no_search=bool(args.no_search))
    try:
        res = demo_sequence.run_demo(env, cfg)
    finally:
        env.close()

    print(f"\nsuccess={res.success} attempts={res.attempts} elapsed={res.elapsed_s:.1f}s")
    print(f"final_distance={res.final_distance_m} bearing={res.final_bearing_deg} conf={res.confirm_conf}")
    for s in res.log:
        print(f"  {s.t:6.2f}s  {s.stage:14s} {s.detail}")
    print(f"VLM calls={env.vlm_calls} failures={env.vlm_failures} "
          f"vlm_time={env.vlm_time_s:.1f}s reanchors={env.reanchors} "
          f"elapsed={res.elapsed_s:.1f}s")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res.as_dict(), ensure_ascii=False, indent=2),
                                 encoding="utf-8")
    return 0 if res.success else 1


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
