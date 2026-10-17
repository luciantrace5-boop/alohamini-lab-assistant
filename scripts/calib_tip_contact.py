#!/usr/bin/env python3
"""标定「贴合态」下的爪尖前方距离偏置。

用法（机械臂保持当前贴合姿态，扭矩保持）：
  1) 爪尖距开关接触面约 1~2mm；可略偏左上，方便升降台看见目标
  2) 若刚做过中距双目，保留 target_id1 缓存（推荐）；近场不必再交会
  3) 主机上：
       .venv/bin/python scripts/calib_tip_contact.py --true-ahead-mm 1.5
  4) 写出 ~/.cache/lerobot/tip_contact_calib.json
     bias_ahead_m = true_ahead - model_ahead
     运行时：effective_ahead ≈ model_ahead + bias

说明：
  - 本标定修正的是「FK 尖 / 锚点」相对真接触沿 tip 前向的系统偏差
  - 左上角毫米级侧偏由 tip 画面伺服务（tip_u），不是本偏置的职责
  - 默认用缓存锚点 + 当前 q 的 FK 刷距离；加 --stereo 才近场再交会（对照用）
"""
from __future__ import annotations

import argparse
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
from target_range import (
    load_latest,
    triangulate_lift_wrist,
    wrist_camera_pose,
)
from visual_approach import (
    claw_tip_state,
    claw_to_target,
    load_tip_uv_cache,
    load_wrist_calibration,
    tip_height_error_m,
    tip_lateral_error_m,
)

OUT_DIR = Path("/tmp/tip_contact_calib")
CALIB_PATH = Path.home() / ".cache/lerobot/tip_contact_calib.json"
CALIB_TMP = Path("/tmp/alohamini_tip_contact_calib.json")


def _read_q_hold() -> np.ndarray:
    from raise_and_wave_left_arm import LeftArmInterface
    from test_analytic_ibvs import LEFT_ARM_PORT

    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        q = arm.get_joint_positions().astype(float)
        print(
            "q_deg=",
            [round(float(x), 2) for x in q],
            flush=True,
        )
        return q
    finally:
        try:
            arm.bus.disconnect(disable_torque=False)
        except Exception:
            arm.disconnect()


def _capture_wrist() -> tuple[np.ndarray, Path]:
    from test_analytic_ibvs import CAMERA_DEVICE, CAMERA_HEIGHT, CAMERA_WIDTH
    from vision_scene_analyzer import capture_jpeg

    jpeg = capture_jpeg(CAMERA_DEVICE, CAMERA_WIDTH, CAMERA_HEIGHT)
    arr = np.frombuffer(jpeg, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("腕相机解码失败")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "wrist_contact.jpg"
    cv2.imwrite(str(path), frame)
    return frame, path


def _project_tip_uv(q: np.ndarray, K: np.ndarray, T_ee2cam: np.ndarray) -> dict:
    robot = AlohaMiniRobotModel()
    tip, _ = claw_tip_state(robot, q)
    T_id1_cam, _, _ = wrist_camera_pose(q)
    p_cam = (np.linalg.inv(T_id1_cam) @ np.append(tip, 1.0))[:3]
    if float(p_cam[2]) <= 1e-6:
        return {"ok": False, "reason": "tip behind camera"}
    u = float(K[0, 0] * p_cam[0] / p_cam[2] + K[0, 2])
    v = float(K[1, 1] * p_cam[1] / p_cam[2] + K[1, 2])
    # 也用手眼 ee 系投影核对
    T_ee = robot.forward_kinematics(np.radians(q))
    p_ee = np.linalg.inv(T_ee) @ np.append(tip, 1.0)
    p_c2 = (T_ee2cam @ p_ee)[:3]
    u2 = float(K[0, 0] * p_c2[0] / p_c2[2] + K[0, 2]) if p_c2[2] > 1e-6 else float("nan")
    v2 = float(K[1, 1] * p_c2[1] / p_c2[2] + K[1, 2]) if p_c2[2] > 1e-6 else float("nan")
    return {
        "ok": True,
        "tip_uv_fk": [u, v],
        "tip_uv_handeye": [u2, v2],
        "p_cam_m": p_cam.tolist(),
        "tip_along_optical_m": float(p_cam[2]),
    }


def _try_stereo(q: np.ndarray, target: str) -> dict | None:
    try:
        from lift_target_observer import (
            _normalize_stereo_pair,
            _vision_request_stereo_pair,
        )
        from vision_scene_analyzer import capture_jpeg
        from test_analytic_ibvs import CAMERA_DEVICE, CAMERA_HEIGHT, CAMERA_WIDTH
    except Exception as exc:
        return {"ok": False, "reason": f"import:{exc}"}

    lift_dev = os.environ.get(
        "LIFT_CAMERA_DEVICE",
        "/dev/v4l/by-id/usb-ZSKJ-260319-K_Integrated_Webcam_HD-video-index0",
    )
    try:
        lift_jpeg = capture_jpeg(lift_dev, 640, 480)
        wrist_jpeg = capture_jpeg(CAMERA_DEVICE, CAMERA_WIDTH, CAMERA_HEIGHT)
        pair_raw = _vision_request_stereo_pair(lift_jpeg, wrist_jpeg, target)
        pair = _normalize_stereo_pair(
            pair_raw, 640, 480, CAMERA_WIDTH, CAMERA_HEIGHT
        )
        lift_det = pair["lift"]
        wrist_det = pair["wrist"]
    except Exception as exc:
        return {"ok": False, "reason": f"vision:{exc}"}

    if not lift_det.get("found") or not wrist_det.get("found"):
        return {
            "ok": False,
            "reason": "detection_failed",
            "landmark": pair.get("landmark"),
            "lift": lift_det,
            "wrist": wrist_det,
        }
    try:
        report = triangulate_lift_wrist(
            q, lift_det["pixel_center"], wrist_det["pixel_center"]
        )
    except Exception as exc:
        return {
            "ok": False,
            "reason": f"triangulate:{exc}",
            "lift_uv": lift_det["pixel_center"],
            "wrist_uv": wrist_det["pixel_center"],
        }
    report["ok"] = True
    report["lift_detection"] = {
        "label": lift_det.get("label"),
        "pixel_center": lift_det["pixel_center"],
    }
    report["wrist_detection"] = {
        "label": wrist_det.get("label"),
        "pixel_center": wrist_det["pixel_center"],
    }
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="标定贴合态 tip ahead 偏置")
    ap.add_argument(
        "--true-ahead-mm",
        type=float,
        default=float(os.environ.get("ACT_TRUE_AHEAD_MM", "1.5")),
        help="人工确认的爪尖前方空隙（mm），默认 1.5",
    )
    ap.add_argument(
        "--stereo",
        action="store_true",
        help="额外做一次近场双目对照（默认只用缓存锚点+FK）",
    )
    ap.add_argument(
        "--target",
        default=os.environ.get("ACT_STEREO_TARGET", "光纤光源开关"),
        help="近场双目 VLM 目标名",
    )
    ap.add_argument(
        "--write",
        action="store_true",
        default=True,
        help="写入 tip_contact_calib.json（默认开）",
    )
    ap.add_argument("--dry-run", action="store_true", help="只打印不写文件")
    args = ap.parse_args()
    true_ahead = float(args.true_ahead_mm) / 1000.0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    q = _read_q_hold()
    frame, wrist_path = _capture_wrist()
    h, w = frame.shape[:2]
    K, T_ee2cam = load_wrist_calibration()
    tip_proj = _project_tip_uv(q, K, T_ee2cam)
    cached_uv, tip_uv_meta = load_tip_uv_cache()

    robot = AlohaMiniRobotModel()
    tip, fwd = claw_tip_state(robot, q)
    T_cam, o_cam, axis = wrist_camera_pose(q)
    tip_along = float(np.dot(tip - o_cam, axis))

    cache = load_latest(max_age_s=None) or {}
    target = cache.get("target_id1_m")
    source = "range_cache"
    stereo_note: dict | None = None

    if target is None:
        print("⚠ 无缓存 target_id1；将尝试 --stereo 或失败", flush=True)
        source = "none"
    else:
        target = np.asarray(target, float).reshape(3)

    if args.stereo or target is None:
        print(f"近场双目对照 target={args.target!r} …", flush=True)
        stereo_note = _try_stereo(q, args.target)
        if stereo_note and stereo_note.get("ok"):
            stereo_t = np.asarray(stereo_note["target_id1_m"], float).reshape(3)
            if target is None:
                target = stereo_t
                source = "near_stereo"
            stereo_note["vs_cache_delta_mm"] = (
                None
                if cache.get("target_id1_m") is None
                else (stereo_t - np.asarray(cache["target_id1_m"], float)).tolist()
            )
        else:
            print(f"  stereo 失败: {(stereo_note or {}).get('reason')}", flush=True)

    if target is None:
        print("ERROR: 没有可用 3D 锚点。请先中距测距成功，或加 --stereo。", flush=True)
        return 2

    dist, model_ahead = claw_to_target(robot, q, target)
    tip_dz = tip_height_error_m(robot, q, target)
    tip_dy = tip_lateral_error_m(robot, q, target)
    bias = true_ahead - float(model_ahead)
    p_cam = (np.linalg.inv(T_cam) @ np.append(target, 1.0))[:3]

    # 标注腕图
    ann = frame.copy()
    if tip_proj.get("ok"):
        u, v = tip_proj["tip_uv_fk"]
        cv2.drawMarker(ann, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 28, 2)
        cv2.putText(ann, "FK_tip", (int(u) + 8, int(v) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    if cached_uv is not None:
        cv2.drawMarker(
            ann,
            (int(cached_uv[0]), int(cached_uv[1])),
            (255, 0, 255),
            cv2.MARKER_TILTED_CROSS,
            24,
            2,
        )
        cv2.putText(
            ann,
            "tip_uv_cache",
            (int(cached_uv[0]) + 8, int(cached_uv[1]) + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 255),
            2,
        )
    cv2.putText(
        ann,
        f"model_ahead={model_ahead*1000:.1f}mm true={true_ahead*1000:.1f}mm bias={bias*1000:+.1f}mm",
        (12, 28),
        cv2.FONT_HERSEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
    )
    cv2.putText(
        ann,
        f"tip_dy={tip_dy*1000:+.1f}mm tip_dz={tip_dz*1000:+.1f}mm src={source}",
        (12, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        2,
    )
    ann_path = OUT_DIR / "wrist_contact_ann.jpg"
    cv2.imwrite(str(ann_path), ann)

    payload = {
        "tick": time.time(),
        "q_deg": [float(x) for x in q],
        "true_ahead_m": true_ahead,
        "model_claw_ahead_m": float(model_ahead),
        "model_claw_dist_m": float(dist),
        "bias_ahead_m": float(bias),
        "bias_ahead_mm": float(bias * 1000),
        "tip_dy_m": float(tip_dy),
        "tip_dz_m": float(tip_dz),
        "tip_along_optical_m": tip_along,
        "target_id1_m": target.tolist(),
        "target_source": source,
        "target_in_cam_m": p_cam.tolist(),
        "wrist_depth_m": float(p_cam[2]),
        "cache_method": cache.get("method"),
        "cache_residual_m": cache.get("ray_residual_m"),
        "tip_proj": tip_proj,
        "tip_uv_cache": None if cached_uv is None else cached_uv.tolist(),
        "tip_uv_meta": tip_uv_meta,
        "stereo": stereo_note,
        "wrist_image": str(wrist_path),
        "ann_image": str(ann_path),
        "note": (
            "bias_ahead_m = true_ahead - model_ahead；"
            "运行时 effective_ahead = model_ahead + bias_ahead_m。"
            "左上侧偏靠 tip_uv 伺服务，不写入此偏置。"
        ),
    }

    print("\n=== tip contact calib ===", flush=True)
    print(f"target_source     : {source}", flush=True)
    print(f"model_ahead       : {model_ahead*1000:+.1f} mm", flush=True)
    print(f"true_ahead        : {true_ahead*1000:+.1f} mm", flush=True)
    print(f"bias_ahead        : {bias*1000:+.1f} mm  ← 将写入标定", flush=True)
    print(f"tip_dy / tip_dz   : {tip_dy*1000:+.1f} / {tip_dz*1000:+.1f} mm", flush=True)
    print(f"tip_along(optical): {tip_along*1000:.1f} mm", flush=True)
    print(f"wrist Z(target)   : {p_cam[2]*1000:.1f} mm", flush=True)
    print(f"ann               : {ann_path}", flush=True)

    if abs(tip_dy) > 0.008 or abs(tip_dz) > 0.008:
        print(
            "提示：侧向/高度偏差 >8mm（你放在左上角是预期的）。"
            "偏置只修前向 ahead；水平对准仍靠 tip_u 画面伺服。",
            flush=True,
        )
    if abs(bias) > 0.04:
        print(
            f"⚠ |bias|={abs(bias)*1000:.0f}mm 很大：检查锚点是否仍是同一开关、"
            "或中距缓存是否过期/漂了。",
            flush=True,
        )

    if args.dry_run:
        print("dry-run：未写文件", flush=True)
        (OUT_DIR / "tip_contact_calib_preview.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return 0

    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    CALIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    CALIB_PATH.write_text(text, encoding="utf-8")
    CALIB_TMP.write_text(text, encoding="utf-8")
    (OUT_DIR / "tip_contact_calib.json").write_text(text, encoding="utf-8")
    print(f"wrote {CALIB_PATH}", flush=True)
    print(f"wrote {CALIB_TMP}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
