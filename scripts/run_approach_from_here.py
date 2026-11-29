#!/usr/bin/env python3
"""从当前姿态：先双目锁定测距，成功后才靠近。无距离数据绝不开始靠近。"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
from lift_target_observer import _normalize_detection, _vision_request, aim_uv_from_color
from raise_and_wave_left_arm import LeftArmInterface
from target_range import (
    TargetRangeEstimator,
    save_latest,
    triangulate_lift_wrist,
)
from test_analytic_ibvs import (
    CAMERA_DEVICE,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    JOINT_NAMES,
    LEFT_ARM_PORT,
)
from vision_scene_analyzer import capture_jpeg
from visual_approach import claw_to_target, run_visual_approach

OUT = Path(os.environ.get("APPROACH_FROM_HERE_OUT", "/tmp/approach_from_here"))
TARGET = os.environ.get("ACT_STEREO_TARGET", "绿色POWER翘板塑料本体中心")
LIFT_DEV = os.environ.get(
    "LIFT_CAMERA_DEVICE",
    "/dev/v4l/by-id/usb-170428-_Integrated_Webcam_HD-video-index0",
)


def _ann(path: Path, jpeg: bytes, det: dict, title: str) -> None:
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return
    cv2.putText(img, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    if det.get("bbox_px"):
        x0, y0, x1, y1 = map(int, det["bbox_px"])
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
    if det.get("pixel_center"):
        cx, cy = map(int, det["pixel_center"])
        cv2.drawMarker(img, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 28, 2)
    cv2.imwrite(str(path), img)


def _usable_track_bbox(bbox, center, w: int, h: int) -> list[int]:
    """绿窗被收到棱上以后框可能只剩几像素，跟踪模板至少要 16px。"""
    if not bbox or len(bbox) != 4:
        return _bbox_around(center, w, h)
    x0, y0, x1, y1 = [float(v) for v in bbox]
    if (x1 - x0) < 16 or (y1 - y0) < 16:
        fixed = _bbox_around(center, w, h, half=28)
        print(f"跟踪框过薄 {bbox}，改用交会点周围：{fixed}", flush=True)
        return fixed
    return [int(v) for v in bbox]


def _bbox_around(uv, w: int, h: int, half: int = 36) -> list[int]:
    u, v = float(uv[0]), float(uv[1])
    return [
        int(max(0, u - half)),
        int(max(0, v - half)),
        int(min(w - 1, u + half)),
        int(min(h - 1, v + half)),
    ]


def _hold_disconnect(arm) -> None:
    try:
        arm.bus.disconnect(disable_torque=False)
        print("测距等待中：总线已断，扭矩保持。", flush=True)
    except Exception:
        try:
            arm.disconnect()
        except Exception:
            pass


def _connect_arm() -> LeftArmInterface:
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    return arm


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ACT_REQUIRE_RANGE", "1")
    os.environ.setdefault("ACT_STEREO_VERIFY", "0")
    os.environ.setdefault("ACT_FORCE_TIP_PHASE", "1")
    os.environ.setdefault("ACT_PAUSE_ON_TIP_PHASE", "0")
    os.environ.setdefault("ACT_TIP_LOCK_ID1", "0")
    os.environ.setdefault("ACT_APPROACH_MAX_STEPS", "40")
    os.environ.setdefault("ACT_CLAW_CLEARANCE_M", "0")
    os.environ.setdefault("VISION_STEREO_TIMEOUT", "150")

    print(f"target={TARGET!r}", flush=True)
    print("1) 读姿态+抓图后断总线，再双目锁定（无测量则中止）", flush=True)

    arm = _connect_arm()
    try:
        q = arm.get_joint_positions().astype(float)
        print("q_deg=", [round(float(x), 2) for x in q], flush=True)
        lift_jpeg = capture_jpeg(LIFT_DEV, 640, 480)
        wrist_jpeg = capture_jpeg(CAMERA_DEVICE, CAMERA_WIDTH, CAMERA_HEIGHT)
        (OUT / "lift_raw.jpg").write_bytes(lift_jpeg)
        (OUT / "wrist_raw.jpg").write_bytes(wrist_jpeg)
    finally:
        _hold_disconnect(arm)

    loc = None
    tri = None
    gates2 = None
    last_err = None
    for attempt in range(1, 5):
        print(f"   两边整图框心 attempt {attempt}/4 …", flush=True)
        t0 = time.time()
        try:
            lift_det = _normalize_detection(_vision_request(lift_jpeg, TARGET, view="升降台"), 640, 480)
            wrist_det = _normalize_detection(
                _vision_request(wrist_jpeg, TARGET, view="腕相机"),
                CAMERA_WIDTH,
                CAMERA_HEIGHT,
            )
            print(f"   detect {time.time()-t0:.1f}s", flush=True)
        except Exception as exc:
            last_err = exc
            print(f"   attempt {attempt} VLM失败 ({time.time()-t0:.1f}s): {exc}", flush=True)
            time.sleep(0.5)
            continue
        lift_det = aim_uv_from_color(lift_det, lift_jpeg, TARGET)
        wrist_det = aim_uv_from_color(wrist_det, wrist_jpeg, TARGET)
        print(
            f"   lift found={lift_det.get('found')} uv={lift_det.get('pixel_center')} "
            f"src={lift_det.get('point_source')} box={lift_det.get('bbox_px')} {lift_det.get('reason')}",
            flush=True,
        )
        print(
            f"   wrist found={wrist_det.get('found')} uv={wrist_det.get('pixel_center')} "
            f"src={wrist_det.get('point_source')} box={wrist_det.get('bbox_px')} {wrist_det.get('reason')}",
            flush=True,
        )
        if not lift_det.get("found") or not lift_det.get("pixel_center"):
            last_err = lift_det.get("reason") or "lift_not_found"
            print(f"   attempt {attempt} 升降未框住目标", flush=True)
            continue
        if not wrist_det.get("found") or not wrist_det.get("pixel_center"):
            last_err = wrist_det.get("reason") or "wrist_not_found"
            print(f"   attempt {attempt} 腕未框住目标", flush=True)
            continue
        try:
            tri_c = triangulate_lift_wrist(q, lift_det["pixel_center"], wrist_det["pixel_center"])
        except Exception as exc:
            last_err = exc
            print(f"   attempt {attempt} 交会失败: {exc}", flush=True)
            continue
        print(
            f"   attempt {attempt} Z={tri_c['wrist_depth_m']*1000:.0f}mm "
            f"res={tri_c['ray_residual_m']*1000:.1f}mm "
            f"t_lift={tri_c.get('t_lift_m')} t_wrist={tri_c.get('t_wrist_m')}",
            flush=True,
        )
        loc = {
            "found": True,
            "accept": True,
            "landmark": TARGET,
            "lift_uv": lift_det["pixel_center"],
            "wrist_uv": wrist_det["pixel_center"],
            "pair": {"lift": lift_det, "wrist": wrist_det},
        }
        tri = tri_c
        gates2 = {"ok": True, "failed": [], "method": "bbox_center"}
        break
    if loc is None or tri is None:
        print(f"ABORT：无法得到合格测距：{last_err}", flush=True)
        return 2

    pair = loc.get("pair") or {}
    _ann(OUT / "lift_lock.jpg", lift_jpeg, pair.get("lift") or {}, "lift/lock")
    _ann(OUT / "wrist_lock.jpg", wrist_jpeg, pair.get("wrist") or {}, "wrist/lock")
    print(
        json.dumps(
            {
                "found": loc.get("found"),
                "accept": loc.get("accept"),
                "landmark": loc.get("landmark"),
                "lift_uv": loc.get("lift_uv"),
                "wrist_uv": loc.get("wrist_uv"),
                "lift_point_source": (pair.get("lift") or {}).get("point_source"),
                "wrist_point_source": (pair.get("wrist") or {}).get("point_source"),
                "lift_v_frac": (pair.get("wrist_green_align") or {}).get("lift_v_frac"),
                "gates": gates2,
                "residual_mm": float(tri["ray_residual_m"]) * 1000,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    report = {
        **tri,
        "method": "stereo_pair_lock",
        "quality": "ok",
        "stereo_landmark": loc.get("landmark"),
        "q_deg": [float(x) for x in q],
        "lift_uv": list(loc["lift_uv"]),
        "wrist_uv": list(loc["wrist_uv"]),
        "updated_at": time.time(),
    }
    save_latest(report)
    est = TargetRangeEstimator.load(max_age_s=None)
    if not est.has_measurement:
        print("ABORT：缓存写入后仍无测量。", flush=True)
        return 5

    robot = AlohaMiniRobotModel()
    dist, ahead = claw_to_target(robot, q, est.target_id1)
    print(
        f"锁定成功 Z={tri['wrist_depth_m']*1000:.0f}mm residual={tri['ray_residual_m']*1000:.1f}mm "
        f"claw_dist={dist*1000:.0f}mm ahead={ahead*1000:.0f}mm → 重连后靠近",
        flush=True,
    )

    wrist_det = pair.get("wrist") or {}
    bbox = wrist_det.get("bbox_px")
    center = loc["wrist_uv"]
    if not bbox:
        bbox = _bbox_around(center, CAMERA_WIDTH, CAMERA_HEIGHT)
    bc = [0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])]
    if abs(bc[0] - center[0]) > 25 or abs(bc[1] - center[1]) > 25:
        bbox = _bbox_around(center, CAMERA_WIDTH, CAMERA_HEIGHT, half=40)
        print(f"跟踪框改用交会点周围：{bbox}", flush=True)
    bbox = _usable_track_bbox(bbox, center, CAMERA_WIDTH, CAMERA_HEIGHT)

    frame = cv2.imdecode(np.frombuffer(wrist_jpeg, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        print("ABORT：腕图解码失败", flush=True)
        return 6
    _ann(
        OUT / "wrist_track_seed.jpg",
        wrist_jpeg,
        {"bbox_px": bbox, "pixel_center": center},
        "track_seed",
    )
    (OUT / "lock_meta.json").write_text(
        json.dumps(
            {
                "q": [float(x) for x in q],
                "bbox": [int(v) for v in bbox],
                "wrist_uv": [float(center[0]), float(center[1])],
                "lift_uv": list(loc["lift_uv"]),
            }
        ),
        encoding="utf-8",
    )
    if os.environ.get("ACT_LOCK_ONLY", "0").strip() in {"1", "on", "true", "yes"}:
        print("LOCK_ONLY：已出图，未开始靠近", flush=True)
        return 0

    return _approach_after_lock(q, frame, bbox, center)


def _approach_after_lock(q, frame, bbox, center) -> int:
    arm = _connect_arm()
    try:
        q_now = arm.get_joint_positions().astype(float)
        dq = float(np.max(np.abs(q_now[:4] - q[:4])))
        print(
            f"重连 Present ID1-4={np.round(q_now[:4],1).tolist()} "
            f"相对锁定时峰值差 {dq:.1f}°",
            flush=True,
        )
        if dq > 8.0:
            print("ABORT：重连后姿态相对锁定时漂移过大，请重新摆位再跑。", flush=True)
            return 9

        grip_name = "arm_left_gripper"
        grip_i = list(JOINT_NAMES).index(grip_name)
        closed = float(AlohaMiniRobotModel.GRIPPER_CLOSED_DEG)
        # 只写夹爪 Goal，禁止 sync_write 全臂（会误动其余舵机/拖垮总线）
        before = float(arm.get_joint_position(grip_name))
        grip_goal = float(np.clip(closed, *arm.joint_limits[grip_i]))
        if abs(before - grip_goal) < 0.4:
            print(f"闭爪已闭合 {before:.1f}°≈{grip_goal:.1f}°，跳过写 Goal", flush=True)
        else:
            arm.set_joint_position(grip_name, grip_goal)
            time.sleep(0.7)
            print(f"闭爪仅写夹爪 {before:.1f}° → {grip_goal:.1f}°", flush=True)

        print("2) 画面跟踪靠近（ACT_REQUIRE_RANGE=1）", flush=True)
        bbox = _usable_track_bbox(bbox, center, CAMERA_WIDTH, CAMERA_HEIGHT)
        approach = run_visual_approach(
            arm,
            initial_frame=frame,
            initial_bbox=bbox,
            initial_center=center,
            left_device=CAMERA_DEVICE,
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
            claw_clearance_m=float(os.environ.get("ACT_CLAW_CLEARANCE_M", "0.005")),
            max_steps=int(os.environ.get("ACT_APPROACH_MAX_STEPS", "28")),
            min_step_deg=float(os.environ.get("ACT_APPROACH_MIN_STEP_DEG", "1.5")),
            debug_dir=OUT,
            lift_uv=None,
            blank_frames=1,
        )
        (OUT / "approach_report.json").write_text(
            json.dumps(
                {k: v for k, v in approach.items() if k != "steps"},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"靠近结束 success={approach.get('success')} "
            f"steps={len(approach.get('steps') or [])} "
            f"final_ahead={approach.get('final_claw_ahead_m')}",
            flush=True,
        )
        return 0 if approach.get("success") else 7
    finally:
        _hold_disconnect(arm)


def _resume_saved_lock() -> int:
    meta = json.loads((OUT / "lock_meta.json").read_text(encoding="utf-8"))
    wrist_jpeg = (OUT / "wrist_raw.jpg").read_bytes()
    frame = cv2.imdecode(np.frombuffer(wrist_jpeg, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        print("ABORT：没有已保存的腕图", flush=True)
        return 6
    q = np.asarray(meta["q"], dtype=float)
    bbox = [int(v) for v in meta["bbox"]]
    center = np.asarray(meta["wrist_uv"], dtype=float)
    print(
        f"沿用已检查的锁定 wrist={np.round(center,1).tolist()} bbox={bbox}",
        flush=True,
    )
    return _approach_after_lock(q, frame, bbox, center)


if __name__ == "__main__":
    if os.environ.get("ACT_RESUME_LOCK", "0").strip() in {"1", "on", "true", "yes"}:
        raise SystemExit(_resume_saved_lock())
    raise SystemExit(main())
