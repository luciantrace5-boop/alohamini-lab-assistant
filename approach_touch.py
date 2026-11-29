#!/usr/bin/env python3
"""测距 → 预测臂可贴距离 → 底盘前进到距离内（可多走）→ 爪尖贴目标。

默认 --dry-run：只读缓存/关节，打印计划，不发底盘也不动手臂。
实机：加 --execute（仍受 CHASSIS_MAX_FORWARD_M 与确认词约束）。

几何约定：
- 目标在左臂 ID1 系：target_id1
- 底盘机体系 +X ≈ ID1 +X（左臂基座装在车体上）
- 「臂可贴」= 只动 ID2/3/4、爪尖高度贴近目标时，沿爪尖前向的几何最大前伸
- 可用臂预算 = 几何×折扣；超出部分 + 额外多走 由底盘完成
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from chassis_forward import chassis_forward
from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
from target_range import FAKE_METHODS, TargetRangeEstimator, load_latest
from visual_approach import claw_tip_state, claw_to_target

# 几何可达再打这个折扣，留给 IBVS/对准余量；底盘宁可多走。
DEFAULT_REACH_USE_FRACTION = 0.55
# 贴合动作：爪尖前方大于该值就继续让底盘靠近，直到爪子够得到。
DEFAULT_CLAW_AHEAD_MAX_M = 0.050
# 底盘额外多走一点（米），把目标送进臂工作区内侧。
DEFAULT_CHASSIS_EXTRA_M = 0.02
# 贴爪目标空隙：略留 5mm，避免撞击后硬顶。
DEFAULT_TOUCH_CLEARANCE_M = 0.005
# 高度约束：贴爪姿态爪尖 Z 相对目标不得偏离超过该值。
MAX_TIP_Z_ERROR_M = 0.045
SOFT_METHODS = set(FAKE_METHODS) | {"fk_from_stored_point"}


def id1_aim_deg(point) -> float:
    """目标相对 ID1 原点的对准角。ID1 增大=向右，与 -atan2(y, x) 一致。"""
    p = np.asarray(point, dtype=float).reshape(3)
    return float(-np.degrees(np.arctan2(p[1], p[0])))


def id1_preaim_half_deg(q_id1_deg: float, target_id1, forward_m: float) -> dict[str, Any]:
    """底盘开到阈值后，对准目标还要让 ID1 转多少；提前只走 25%。"""
    arrived = np.asarray(target_id1, dtype=float).reshape(3).copy()
    arrived[0] -= max(0.0, float(forward_m))
    if float(np.hypot(arrived[0], arrived[1])) < 0.05:
        return {"full_deg": 0.0, "half_deg": 0.0, "aim_after_deg": float(q_id1_deg)}
    aim_after = id1_aim_deg(arrived)
    full = aim_after - float(q_id1_deg)
    full = (full + 180.0) % 360.0 - 180.0
    return {
        "full_deg": float(full),
        "half_deg": float(0.25 * full),
        "aim_after_deg": float(aim_after),
    }


def lift_target_distance_m(target_id1) -> float:
    """升降相机光心到目标点的距离（米）。"""
    from target_range import lift_camera_pose

    _rotation, origin, _tag = lift_camera_pose()
    delta = np.asarray(target_id1, dtype=float).reshape(3) - np.asarray(origin, dtype=float)
    return float(np.linalg.norm(delta))


def predict_arm_touch_reach_m(
    q_deg,
    target_id1,
    *,
    z_tol_m: float = MAX_TIP_Z_ERROR_M,
) -> dict[str, Any]:
    """只动 ID2/3/4，预测爪尖沿当前前向还能前伸多远并可碰到目标高度。

    返回 geometric_reach_m：关节限位内、高度仍贴目标时，爪尖沿当前 claw_forward
    能前进的最大距离。这是「只动手臂可贴」的几何上界，不是 IBVS 一步能走完的距离。
    """
    robot = AlohaMiniRobotModel()
    q0 = np.asarray(q_deg, dtype=float).reshape(-1)
    target = np.asarray(target_id1, dtype=float).reshape(3)
    tip0, fwd0 = claw_tip_state(robot, q0)
    limits = np.degrees(AlohaMiniRobotModel.JOINT_LIMITS)

    # 在限位内采样 ID2/3/4；ID1/5/6/7 保持当前（贴爪主要靠肩肘）。
    grids = [
        np.linspace(limits[1, 0], limits[1, 1], 13),
        np.linspace(limits[2, 0], limits[2, 1], 17),
        np.linspace(limits[3, 0], limits[3, 1], 17),
    ]
    best_s = 0.0
    best_q = q0.copy()
    best_tip = tip0.copy()
    for j2 in grids[0]:
        for j3 in grids[1]:
            for j4 in grids[2]:
                qq = q0.copy()
                qq[1], qq[2], qq[3] = float(j2), float(j3), float(j4)
                tip, _ = claw_tip_state(robot, qq)
                if abs(float(tip[2] - target[2])) > z_tol_m:
                    continue
                s = float(np.dot(tip - tip0, fwd0))
                if s > best_s:
                    best_s = s
                    best_q = qq
                    best_tip = tip.copy()

    return {
        "geometric_reach_m": best_s,
        "tip0_id1_m": tip0.tolist(),
        "forward0_id1": fwd0.tolist(),
        "best_q_deg": best_q.tolist(),
        "best_tip_id1_m": best_tip.tolist(),
        "z_tol_m": float(z_tol_m),
        "note": "只扫 ID2/3/4；高度贴近目标 Z；沿当前爪尖前向投影",
    }


def _load_q_and_target(
    *,
    q_json: Path | None,
    allow_soft: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    report = load_latest(max_age_s=None) or {}
    if q_json is not None:
        payload = json.loads(q_json.read_text(encoding="utf-8"))
        q = np.asarray(payload.get("q_deg") or payload, dtype=float).reshape(-1)
    else:
        q_raw = report.get("q_deg")
        if not q_raw:
            raise RuntimeError("缓存无 q_deg，请用 --q-json 提供当前关节角")
        q = np.asarray(q_raw, dtype=float).reshape(-1)

    target = report.get("target_id1_m")
    if target is None:
        raise RuntimeError("缓存无 target_id1_m，请先完成测距（双目/运动交会）")
    target = np.asarray(target, dtype=float).reshape(3)

    method = str(report.get("method") or "")
    soft = method in SOFT_METHODS or report.get("wrist_depth_m") is None
    if soft and not allow_soft:
        raise RuntimeError(
            f"当前测距 method={method!r} 不够硬，拒绝规划。"
            "需要 stereo/motion 测量，或加 --allow-soft-range 仅做 dry-run 推演。"
        )
    meta = {
        "method": method,
        "quality": report.get("quality"),
        "wrist_distance_m": report.get("wrist_distance_m"),
        "wrist_depth_m": report.get("wrist_depth_m"),
        "ray_residual_m": report.get("ray_residual_m"),
        "updated_at": report.get("updated_at"),
        "soft_range": soft,
        "source": "target_range_cache",
    }
    return q, target, meta


def plan_approach_touch(
    q_deg,
    target_id1,
    *,
    arm_budget_m: float | None = None,
    touch_clearance_m: float = DEFAULT_TOUCH_CLEARANCE_M,
    reach_use_fraction: float = DEFAULT_REACH_USE_FRACTION,
    chassis_extra_m: float = DEFAULT_CHASSIS_EXTRA_M,
    max_chassis_m: float | None = None,
    ahead_max_m: float | None = None,
    lift_max_m: float | None = None,
    range_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """根据测距与当前关节，规划底盘前进量与后续贴爪参数。

    流程：先预测「只动手臂可贴」的几何前伸 → 打折成可用臂预算 →
    底盘把 claw_ahead 降到该预算内，并再多走 chassis_extra_m。
    """
    robot = AlohaMiniRobotModel()
    q = np.asarray(q_deg, dtype=float).reshape(-1)
    target = np.asarray(target_id1, dtype=float).reshape(3)
    tip, forward = claw_tip_state(robot, q)
    claw_dist, claw_ahead = claw_to_target(robot, q, target)

    reach = predict_arm_touch_reach_m(q, target)
    geom = float(reach["geometric_reach_m"])
    if arm_budget_m is None:
        # 几何上界打折；并至少留出贴爪空隙。
        arm_budget = max(float(touch_clearance_m) + 0.01, geom * float(reach_use_fraction))
    else:
        arm_budget = float(arm_budget_m)

    max_chassis = float(
        max_chassis_m
        if max_chassis_m is not None
        else os.environ.get("CHASSIS_MAX_FORWARD_M", "0.25")
    )
    lift_dist = lift_target_distance_m(target)
    # 贴合：爪尖前方收到 ahead_max 以内。未指定时仍用臂预算。
    if lift_max_m is None and ahead_max_m is None:
        env_ahead = os.environ.get("ACT_CLAW_AHEAD_MAX_M", "").strip()
        if env_ahead:
            ahead_max_m = float(env_ahead)
    if lift_max_m is not None:
        desired_after = float(lift_max_m)
        chassis_extra_m = 0.0
        raw_forward = float(lift_dist) - desired_after
    elif ahead_max_m is not None:
        desired_after = float(ahead_max_m)
        chassis_extra_m = 0.0
        raw_forward = float(claw_ahead) - desired_after
    else:
        desired_after = max(float(arm_budget), float(touch_clearance_m))
        raw_forward = float(claw_ahead) - desired_after + float(chassis_extra_m)
    if raw_forward < 0.01:
        chassis_m = 0.0
        if lift_max_m is not None:
            reason = (
                f"升降相机距离 {lift_dist*1000:.0f}mm 已在 {desired_after*1000:.0f}mm 内，底盘不必前进"
            )
        else:
            reason = (
                f"爪尖前方 {claw_ahead*1000:.0f}mm 已在 {desired_after*1000:.0f}mm 阈值内，底盘不必前进"
            )
    else:
        chassis_m = min(raw_forward, max_chassis)
        if lift_max_m is not None:
            reason = (
                f"升降相机距离 {lift_dist*1000:.0f}mm 在 {desired_after*1000:.0f}mm 外，"
                f"底盘前进 {chassis_m*1000:.0f}mm"
            )
        elif ahead_max_m is not None:
            reason = (
                f"爪尖前方 {claw_ahead*1000:.0f}mm 在 {desired_after*1000:.0f}mm 阈值外，"
                f"底盘前进 {chassis_m*1000:.0f}mm"
            )
        else:
            reason = (
                f"只动手臂几何可贴约 {geom*1000:.0f}mm，可用预算 "
                f"{desired_after*1000:.0f}mm（×{reach_use_fraction:.2f}）；"
                f"爪尖前方 {claw_ahead*1000:.0f}mm，底盘前进 {chassis_m*1000:.0f}mm"
                f"（含多走 {chassis_extra_m*1000:.0f}mm）"
            )
        if raw_forward > max_chassis + 1e-9:
            reason += f"；已夹紧到上限 {max_chassis*1000:.0f}mm，仍可能够不着"

    body_x = np.array([1.0, 0.0, 0.0])
    forward_align = float(np.dot(forward, body_x))
    predicted_target = target.copy()
    predicted_target[0] -= chassis_m
    pred_dist, pred_ahead = claw_to_target(robot, q, predicted_target)

    plan = {
        "ok": True,
        "dry_run": True,
        "reason": reason,
        "range": range_meta or {},
        "arm_reach_predict": {
            **reach,
            "usable_budget_m": arm_budget,
            "reach_use_fraction": float(reach_use_fraction),
            "chassis_extra_m": float(chassis_extra_m),
        },
        "current": {
            "q_deg": q.tolist(),
            "target_id1_m": target.tolist(),
            "claw_tip_id1_m": tip.tolist(),
            "claw_forward_id1": forward.tolist(),
            "claw_distance_m": claw_dist,
            "claw_ahead_m": claw_ahead,
            "lift_distance_m": lift_dist,
            "forward_align_body_x": forward_align,
            "target_xy_range_m": float(np.linalg.norm(target[:2])),
        },
        "chassis": {
            "delta_m": chassis_m,
            "max_m": max_chassis,
            "x_vel_mps": float(os.environ.get("CHASSIS_X_VEL", "0.08")),
            "assumption": "body_+X ≈ ID1_+X；前进后 target.x -= delta",
        },
        "after_chassis_predicted": {
            "target_id1_m": predicted_target.tolist(),
            "claw_distance_m": pred_dist,
            "claw_ahead_m": pred_ahead,
        },
        "arm_touch": {
            "claw_clearance_m": float(touch_clearance_m),
            "arm_approach_budget_m": arm_budget,
            "suggested_cmd": (
                "lift_camera_to_left_view.py <目标> --execute --auto-confirm "
                f"--stage approach --claw-clearance-m {touch_clearance_m:.3f} "
                "--approach-max-steps 12 --return-holding"
            ),
        },
        "warnings": [],
    }
    if geom < 0.02:
        plan["warnings"].append(
            "当前高度约束下手臂几乎无法再沿爪尖前向贴到目标，主要靠底盘靠近"
        )
    if forward_align < 0.85:
        plan["warnings"].append(
            f"爪尖前向与机体系 +X 对齐仅 {forward_align:.2f}，开环前进后 claw_ahead 预测偏差可能较大"
        )
    if (range_meta or {}).get("soft_range"):
        plan["warnings"].append(
            f"测距 method={(range_meta or {}).get('method')!r} 是软估计（非双目/运动交会），距离可能偏近或偏远"
        )
    if pred_ahead > arm_budget + 0.03:
        plan["warnings"].append(
            f"预测贴爪前 claw_ahead 仍有 {pred_ahead*1000:.0f}mm，可能仍偏远"
        )
    if claw_ahead < 0:
        plan["warnings"].append("claw_ahead 为负：目标已在爪尖后方/侧面，前进可能帮倒忙")
        plan["ok"] = False
    return plan


def relock_stereo(
    target_name: str,
    *,
    before_capture=None,
    navigation_min_confidence: float = 0.70,
    navigation_max_capture_age_s: float = 8.0,
    navigation_max_pair_skew_s: float = 0.10,
) -> dict[str, Any]:
    """重新锁定目标：两边整图框心再交会。不沿用旧对应点，也不平移移动前的三维点。"""
    from lift_target_observer import _normalize_detection, _vision_request, aim_uv_from_color
    from target_range import save_latest, triangulate_lift_wrist
    from test_analytic_ibvs import CAMERA_DEVICE, CAMERA_HEIGHT, CAMERA_WIDTH, LEFT_ARM_PORT
    from vision_scene_analyzer import capture_jpeg
    from visual_approach import claw_to_target
    from raise_and_wave_left_arm import LeftArmInterface

    name = (target_name or "").strip() or os.environ.get("ACT_STEREO_TARGET", "").strip() or "目标"
    lift_dev = os.environ.get(
        "LIFT_CAMERA_DEVICE",
        "/dev/v4l/by-id/usb-170428-_Integrated_Webcam_HD-video-index0",
    )
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        q = arm.get_joint_positions().astype(float)
    finally:
        try:
            arm.bus.disconnect(disable_torque=False)
        except Exception:
            pass
    base_pose_snapshot = before_capture() if callable(before_capture) else None
    lift_capture_start_ns = time.time_ns()
    lift_jpeg = capture_jpeg(lift_dev, 640, 480)
    lift_capture_end_ns = time.time_ns()
    wrist_capture_start_ns = time.time_ns()
    wrist_jpeg = capture_jpeg(CAMERA_DEVICE, CAMERA_WIDTH, CAMERA_HEIGHT)
    wrist_capture_end_ns = time.time_ns()
    lift_stamp_ns = (lift_capture_start_ns + lift_capture_end_ns) // 2
    wrist_stamp_ns = (wrist_capture_start_ns + wrist_capture_end_ns) // 2
    pair_skew_s = abs(lift_stamp_ns - wrist_stamp_ns) / 1e9
    measurement_stamp_ns = (lift_stamp_ns + wrist_stamp_ns) // 2
    measurement_age_s = max(0.0, time.time() - measurement_stamp_ns / 1e9)
    stamp = {
        "sec": measurement_stamp_ns // 1_000_000_000,
        "nanosec": measurement_stamp_ns % 1_000_000_000,
    }
    if pair_skew_s > navigation_max_pair_skew_s:
        return {
            "ok": False,
            "error": "双目图像采样时间差 {:.3f}s 超过导航测量门限 {:.3f}s".format(
                pair_skew_s, navigation_max_pair_skew_s),
            "wrist_missing": False,
            "navigation_measurement": {
                "actionable": False,
                "reason": "stereo_frame_pair_not_synchronized",
                "frame_id": "left_id1",
                "frame_age_s": measurement_age_s,
                "stamp": stamp,
            },
        }
    last_reason = "no_attempt"
    saw_lift = False
    saw_wrist = False
    for attempt in range(1, 5):
        print(f"   重新锁定 attempt {attempt}/4 目标={name!r}", flush=True)
        try:
            lift_det = _normalize_detection(
                _vision_request(lift_jpeg, name, view="升降台"), 640, 480
            )
            wrist_det = _normalize_detection(
                _vision_request(wrist_jpeg, name, view="腕相机"),
                CAMERA_WIDTH,
                CAMERA_HEIGHT,
            )
        except Exception as exc:
            last_reason = str(exc)
            print(f"   重新锁定 VLM 失败: {exc}", flush=True)
            time.sleep(0.4)
            continue
        lift_det = aim_uv_from_color(lift_det, lift_jpeg, name)
        wrist_det = aim_uv_from_color(wrist_det, wrist_jpeg, name)
        lift_ok = bool(lift_det.get("found") and lift_det.get("pixel_center"))
        wrist_ok = bool(wrist_det.get("found") and wrist_det.get("pixel_center"))
        saw_lift = saw_lift or lift_ok
        saw_wrist = saw_wrist or wrist_ok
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
        if not lift_ok:
            last_reason = str(lift_det.get("reason") or "lift_not_found")
            continue
        if not wrist_ok:
            last_reason = str(wrist_det.get("reason") or "wrist_not_found")
            continue
        try:
            tri = triangulate_lift_wrist(q, lift_det["pixel_center"], wrist_det["pixel_center"])
        except Exception as exc:
            last_reason = str(exc)
            print(f"   重新锁定交会失败: {exc}", flush=True)
            continue
        robot = AlohaMiniRobotModel()
        dist, ahead = claw_to_target(robot, q, tri["target_id1_m"])
        lift_dist = lift_target_distance_m(tri["target_id1_m"])
        report = dict(tri)
        report.update(
            {
                "method": "stereo_relock_bbox",
                "quality": "ok",
                "stereo_landmark": name,
                "q_deg": [float(x) for x in q],
                "lift_uv": list(lift_det["pixel_center"]),
                "wrist_uv": list(wrist_det["pixel_center"]),
                "lift_confidence": float(lift_det.get("confidence", 0.0)),
                "wrist_confidence": float(wrist_det.get("confidence", 0.0)),
                "lift_capture_stamp": {
                    "sec": lift_stamp_ns // 1_000_000_000,
                    "nanosec": lift_stamp_ns % 1_000_000_000,
                },
                "wrist_capture_stamp": {
                    "sec": wrist_stamp_ns // 1_000_000_000,
                    "nanosec": wrist_stamp_ns % 1_000_000_000,
                },
                "capture_pair_skew_s": pair_skew_s,
                "updated_at": time.time(),
            }
        )
        save_latest(report)
        nav_confidence = min(
            float(lift_det.get("confidence", 0.0)),
            float(wrist_det.get("confidence", 0.0)),
        )
        nav_measurement = {
            "actionable": bool(
                base_pose_snapshot is not None
                and str(base_pose_snapshot.get("frame_id")) == "map"
                and nav_confidence >= navigation_min_confidence
                and measurement_age_s <= navigation_max_capture_age_s
                and pair_skew_s <= navigation_max_pair_skew_s
            ),
            "frame_id": "left_id1",
            "target_id1_m": list(tri["target_id1_m"]),
            "range_m": float(np.linalg.norm(np.asarray(tri["target_id1_m"], dtype=float))),
            "confidence": nav_confidence,
            "quality": "ok",
            "method": "stereo_relock_bbox",
            "frame_age_s": measurement_age_s,
            "stamp": stamp,
            "capture_pair_skew_s": pair_skew_s,
            "base_pose_map_snapshot": base_pose_snapshot,
        }
        if nav_measurement["actionable"] is not True:
            nav_measurement["reason"] = (
                "missing_or_unusable_base_pose_snapshot_or_detection_quality"
            )
        print(
            f"   重新锁定成功 升降距离={lift_dist*1000:.0f}mm "
            f"ahead={ahead*1000:.0f}mm residual={float(tri['ray_residual_m'])*1000:.1f}mm",
            flush=True,
        )
        return {
            "ok": True,
            "q_deg": [float(x) for x in q],
            "lift_uv": list(lift_det["pixel_center"]),
            "wrist_uv": list(wrist_det["pixel_center"]),
            "claw_dist_m": float(dist),
            "claw_ahead_m": float(ahead),
            "lift_distance_m": float(lift_dist),
            "wrist_depth_m": float(tri["wrist_depth_m"]),
            "t_lift_m": float(tri.get("t_lift_m") or 0.0),
            "ray_residual_m": float(tri["ray_residual_m"]),
            "target_id1_m": list(tri["target_id1_m"]),
            "navigation_measurement": nav_measurement,
            "base_pose_map_snapshot": base_pose_snapshot,
            "wrist_missing": False,
        }
    return {
        "ok": False,
        "error": last_reason,
        "wrist_missing": not saw_wrist,
        "lift_found": saw_lift,
    }


def _measure_claw_ahead_stereo(target_name: str) -> dict[str, Any]:
    """底盘前后重新锁定再测距。保留旧函数名。"""
    return relock_stereo(target_name)


def _start_lekiwi_for_chassis() -> None:
    """动底盘前必须拉起 lekiwi；动完由 _stop_lekiwi_after_chassis 关掉，勿占臂总线。"""
    script = Path(__file__).resolve().parent / "scripts" / "_pi_start_lekiwi.sh"
    if not script.is_file():
        print("未找到 _pi_start_lekiwi.sh", flush=True)
        return
    print("底盘前：启动 lekiwi_host", flush=True)
    subprocess.run(["bash", str(script)], check=False)
    time.sleep(0.8)


def _stop_lekiwi_after_chassis() -> None:
    print("底盘后：关闭 lekiwi_host，释放总线", flush=True)
    subprocess.run(
        ["pkill", "-f", "lerobot.robots.alohamini.lekiwi_host"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.8)


def execute_plan(
    plan: dict[str, Any],
    *,
    execute: bool,
    target_name: str = "",
) -> dict[str, Any]:
    """执行底盘段；手臂贴爪留给 lift_camera_to_left_view，本脚本不代跑。"""
    out = dict(plan)
    out["dry_run"] = not execute
    delta = float(plan["chassis"]["delta_m"])
    if not execute:
        out["chassis_result"] = {"skipped": True, "reason": "dry-run"}
        return out
    if abs(delta) < 0.005:
        out["chassis_result"] = {"skipped": True, "reason": "delta≈0"}
        return out
    confirm = os.environ.get("APPROACH_TOUCH_CONFIRM", "").strip()
    if confirm != "DRIVE_FORWARD":
        # 交互确认，避免误触
        try:
            typed = input("输入 DRIVE_FORWARD 执行底盘前进，其他输入取消： ").strip()
        except EOFError:
            typed = ""
        if typed != "DRIVE_FORWARD":
            out["chassis_result"] = {"skipped": True, "reason": "未确认"}
            out["ok"] = False
            return out

    ahead_before = float(plan.get("current", {}).get("claw_ahead_m") or float("nan"))
    stereo_before = None
    stereo_after: dict[str, Any] | None = None
    if not isinstance(target_name, str):
        target_name = ""
    target_name = (target_name or os.environ.get("ACT_STEREO_TARGET", "")).strip()
    print(
        f"[chassis] 沿用已有测距，ID1 预摆后直接前进 {delta*1000:.0f}mm，走完再双目锁定",
        flush=True,
    )

    # chassis_forward 内已写死：动前开 lekiwi、动完关；此处不再包一层以免双重启停
    result = chassis_forward(
        delta,
        x_vel_mps=float(plan["chassis"]["x_vel_mps"]),
        manage_lekiwi=True,
    )
    out["chassis_result"] = result
    if result.get("ok") is not True:
        out["ok"] = False
        out["error"] = (
            "底盘运动后的停轮状态无法确认；停止后续双目重锁和机械臂靠近。"
        )
        return out

    if os.environ.get("CHASSIS_STEREO_CHECK", "1").strip() not in {"0", "off", "false", "no"}:
        try:
            time.sleep(0.4)
            stereo_after = _measure_claw_ahead_stereo(target_name)
            if stereo_after.get("ok") and np.isfinite(ahead_before):
                ahead_after = float(stereo_after["claw_ahead_m"])
                measured_delta = ahead_before - ahead_after  # 前进应使 ahead 变小
                err = measured_delta - delta
                cmp = {
                    "commanded_delta_m": delta,
                    "ahead_before_m": ahead_before,
                    "ahead_after_m": ahead_after,
                    "measured_delta_m": measured_delta,
                    "error_m": err,
                    "error_mm": err * 1000.0,
                    "relative_error": (err / delta) if abs(delta) > 1e-6 else None,
                }
                out["chassis_stereo_compare"] = cmp
                print(
                    f"[chassis_stereo] 前进后 ahead={ahead_after*1000:.1f}mm "
                    f"实测Δ={measured_delta*1000:.1f}mm 命令Δ={delta*1000:.1f}mm "
                    f"误差={err*1000:.1f}mm ({(err/delta*100) if abs(delta)>1e-6 else float('nan'):+.1f}%)",
                    flush=True,
                )
                Path("/tmp/chassis_stereo_compare.json").write_text(
                    json.dumps(
                        {
                            "stereo_before": stereo_before,
                            "stereo_after": stereo_after,
                            "compare": cmp,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
        except Exception as exc:
            stereo_after = {"ok": False, "error": str(exc)}
            out["chassis_stereo_compare_error"] = str(exc)
        if not stereo_after.get("ok"):
            out["ok"] = False
            out["error"] = (
                "底盘运动后双目重锁失败；停止本轮靠近，需重新观察并测距。"
            )
        else:
            try:
                post_ahead_m = float(stereo_after.get("claw_ahead_m"))
            except (TypeError, ValueError, OverflowError):
                post_ahead_m = float("nan")
            if not np.isfinite(post_ahead_m):
                out["ok"] = False
                out["error"] = (
                    "底盘运动后的双目结果缺少有效爪尖前方距离；停止本轮靠近。"
                )
    else:
        out["post_motion_verification"] = "disabled"
    out["stereo_before"] = stereo_before
    out["stereo_after"] = stereo_after

    # 靠近后的距离只认重新锁定写进缓存的点。不再把移动前的三维点按命令平移。
    out["cache_updated_from_stereo"] = bool(stereo_after and stereo_after.get("ok"))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="测距后底盘前进再贴爪（默认 dry-run）")
    parser.add_argument("--dry-run", action="store_true", default=True, help="只规划不运动（默认）")
    parser.add_argument("--execute", action="store_true", help="实际发底盘 x.vel（需确认词）")
    parser.add_argument("--q-json", type=Path, help="关节角 JSON，缺省读测距缓存 q_deg")
    parser.add_argument(
        "--allow-soft-range",
        action="store_true",
        help="允许用 fk_from_stored_point 等软测距做规划",
    )
    parser.add_argument(
        "--arm-budget-m",
        type=float,
        default=None,
        help="手动指定臂可贴预算；默认=几何预测×折扣",
    )
    parser.add_argument(
        "--reach-use-fraction",
        type=float,
        default=DEFAULT_REACH_USE_FRACTION,
        help="几何可贴距离的使用比例，默认 0.55（底盘多承担）",
    )
    parser.add_argument(
        "--chassis-extra-m",
        type=float,
        default=DEFAULT_CHASSIS_EXTRA_M,
        help="底盘额外多走的距离，默认 0.02m",
    )
    parser.add_argument("--touch-clearance-m", type=float, default=DEFAULT_TOUCH_CLEARANCE_M)
    parser.add_argument("--max-chassis-m", type=float, default=None)
    parser.add_argument("--output", type=Path, default=Path("/tmp/approach_touch_plan.json"))
    args = parser.parse_args()

    do_execute = bool(args.execute)
    allow_soft = bool(args.allow_soft_range) or not do_execute

    q, target, meta = _load_q_and_target(q_json=args.q_json, allow_soft=allow_soft)
    plan = plan_approach_touch(
        q,
        target,
        arm_budget_m=args.arm_budget_m,
        touch_clearance_m=args.touch_clearance_m,
        reach_use_fraction=args.reach_use_fraction,
        chassis_extra_m=args.chassis_extra_m,
        max_chassis_m=args.max_chassis_m,
        range_meta=meta,
    )
    out = execute_plan(plan, execute=do_execute)

    text = json.dumps(out, ensure_ascii=False, indent=2)
    args.output.write_text(text + "\n", encoding="utf-8")
    print(text)

    cur = out["current"]
    reach = out.get("arm_reach_predict") or {}
    print(
        f"\n摘要: 臂几何可贴={reach.get('geometric_reach_m', 0)*1000:.0f}mm "
        f"可用预算={reach.get('usable_budget_m', 0)*1000:.0f}mm；"
        f"claw_ahead={cur['claw_ahead_m']*1000:.0f}mm "
        f"→ 底盘 {out['chassis']['delta_m']*1000:.0f}mm "
        f"→ 预测 ahead={out['after_chassis_predicted']['claw_ahead_m']*1000:.0f}mm "
        f"→ 贴爪空隙 {out['arm_touch']['claw_clearance_m']*1000:.0f}mm",
        file=sys.stderr,
    )
    for w in out.get("warnings") or []:
        print(f"警告: {w}", file=sys.stderr)
    if do_execute:
        print(f"底盘结果: {out.get('chassis_result')}", file=sys.stderr)
    else:
        print("dry-run：未发送底盘/手臂命令。", file=sys.stderr)
    return 0 if out.get("ok", True) else 2


if __name__ == "__main__":
    raise SystemExit(main())
