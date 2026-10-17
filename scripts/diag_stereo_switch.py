#!/usr/bin/env python3
"""双目测距故障诊断：升降台 + 腕相机，目标默认「光纤光源开关」。

不假定交会成功；把射线、交点、门槛逐项写入 /tmp/stereo_diag_*.json。
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from lift_target_observer import (
    _normalize_detection,
    _vision_request,
    localize_stereo_correspondence,
    stereo_soft_gates,
)
from target_range import (
    LEFT_K_PATH,
    LIFT_K_PATH,
    MAX_DEPTH_M,
    MAX_STEREO_RESIDUAL_M,
    MIN_DEPTH_M,
    _camera_depth,
    _load_camera,
    closest_points_on_rays,
    lift_camera_pose,
    pixel_to_ray,
    triangulate_lift_wrist,
    wrist_camera_pose,
)
from vision_scene_analyzer import capture_jpeg

W, H = 640, 480
OUT = Path("/tmp/stereo_diag")
TARGET = os.environ.get("ACT_STEREO_TARGET", "光纤光源开关")


def _annotate(path: Path, jpeg: bytes, det: dict, title: str) -> None:
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return
    cv2.putText(img, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    if det.get("found") and det.get("bbox_px"):
        x0, y0, x1, y1 = map(int, det["bbox_px"])
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cx, cy = det["pixel_center"]
        cv2.drawMarker(img, (int(cx), int(cy)), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        cv2.putText(
            img,
            f"{det.get('label','')} {float(det.get('confidence') or 0):.2f}",
            (x0, max(48, y0 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            1,
        )
    else:
        cv2.putText(
            img,
            f"NOT FOUND: {det.get('reason','')[:40]}",
            (12, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
        )
    cv2.imwrite(str(path), img)


def _read_q() -> np.ndarray:
    from raise_and_wave_left_arm import LeftArmInterface
    from test_analytic_ibvs import LEFT_ARM_PORT

    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        q = arm.get_joint_positions().astype(float)
        print(
            "q_deg ID1-4/grip=",
            [round(float(x), 2) for x in q[:4]],
            round(float(q[-1]), 2),
            flush=True,
        )
        return q
    finally:
        # 只读位姿；尽量保持当前扭矩状态（若未上电则本就松开）
        try:
            arm.bus.disconnect(disable_torque=False)
        except Exception:
            arm.disconnect()


def _gate_checks(t_lift: float, t_wrist: float, residual: float, depth: float | None) -> list[dict]:
    checks = []
    checks.append(
        {
            "name": "t_lift_forward",
            "ok": t_lift >= 0.08,
            "value_m": t_lift,
            "threshold_m": 0.08,
            "detail": "升降射线参数 t_lift 需≥80mm（交点在升降相机前方）",
        }
    )
    checks.append(
        {
            "name": "t_wrist_forward",
            "ok": t_wrist >= 0.08,
            "value_m": t_wrist,
            "threshold_m": 0.08,
            "detail": "腕射线参数 t_wrist 需≥80mm（交点在腕相机前方）",
        }
    )
    checks.append(
        {
            "name": "residual",
            "ok": residual <= MAX_STEREO_RESIDUAL_M,
            "value_m": residual,
            "threshold_m": MAX_STEREO_RESIDUAL_M,
            "detail": f"两射线最近点间距需≤{MAX_STEREO_RESIDUAL_M*1000:.0f}mm",
        }
    )
    if depth is not None:
        checks.append(
            {
                "name": "wrist_depth_band",
                "ok": MIN_DEPTH_M <= depth <= MAX_DEPTH_M,
                "value_m": depth,
                "threshold_m": [MIN_DEPTH_M, MAX_DEPTH_M],
                "detail": f"腕相机深度需在 [{MIN_DEPTH_M},{MAX_DEPTH_M}] m",
            }
        )
    return checks


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    fault: dict = {
        "target": TARGET,
        "started_at": started,
        "stage": "init",
        "ok": False,
        "faults": [],
    }

    try:
        fault["stage"] = "read_q"
        q = _read_q()
        fault["q_deg"] = q.tolist()
    except Exception as exc:
        fault["faults"].append({"stage": "read_q", "error": str(exc), "tb": traceback.format_exc()})
        (OUT / "report.json").write_text(json.dumps(fault, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(fault, ensure_ascii=False, indent=2))
        return 2

    try:
        fault["stage"] = "lift_extrinsic"
        R_lift, origin_lift, lift_src = lift_camera_pose()
        fault["lift_extrinsic"] = {
            "source": lift_src,
            "origin_id1_m": origin_lift.tolist(),
            "origin_id1_mm": (origin_lift * 1000).round(1).tolist(),
            "R": R_lift.tolist(),
            "note": (
                "model_extrinsics=口述安装位姿；若存在实测标定且 spread≤20mm 才会用 measured"
            ),
        }
        print(f"lift_ext={lift_src} origin_mm={fault['lift_extrinsic']['origin_id1_mm']}", flush=True)
    except Exception as exc:
        fault["faults"].append({"stage": "lift_extrinsic", "error": str(exc)})
        (OUT / "report.json").write_text(json.dumps(fault, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(fault, ensure_ascii=False, indent=2))
        return 2

    try:
        fault["stage"] = "wrist_pose"
        T_wrist, origin_wrist, axis_wrist = wrist_camera_pose(q)
        fault["wrist_pose"] = {
            "origin_id1_m": origin_wrist.tolist(),
            "origin_id1_mm": (origin_wrist * 1000).round(1).tolist(),
            "optical_axis_id1": axis_wrist.tolist(),
            "baseline_lift_to_wrist_mm": float(np.linalg.norm(origin_wrist - origin_lift) * 1000),
        }
        print(
            f"wrist_pos_mm={fault['wrist_pose']['origin_id1_mm']} "
            f"baseline_lift_wrist={fault['wrist_pose']['baseline_lift_to_wrist_mm']:.1f}mm",
            flush=True,
        )
    except Exception as exc:
        fault["faults"].append({"stage": "wrist_pose", "error": str(exc), "tb": traceback.format_exc()})
        (OUT / "report.json").write_text(json.dumps(fault, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(fault, ensure_ascii=False, indent=2))
        return 2

    try:
        fault["stage"] = "capture"
        lift_jpeg = capture_jpeg(
            "/dev/v4l/by-id/usb-ZSKJ-260319-K_Integrated_Webcam_HD-video-index0", W, H
        )
        wrist_jpeg = capture_jpeg(
            "/dev/v4l/by-id/usb-KD-231023-J_Integrated_Webcam_HD-video-index0", W, H
        )
        (OUT / "lift_raw.jpg").write_bytes(lift_jpeg)
        (OUT / "wrist_raw.jpg").write_bytes(wrist_jpeg)
        fault["capture"] = {"lift_bytes": len(lift_jpeg), "wrist_bytes": len(wrist_jpeg)}
        print(f"captured lift={len(lift_jpeg)}B wrist={len(wrist_jpeg)}B", flush=True)
    except Exception as exc:
        fault["faults"].append({"stage": "capture", "error": str(exc), "tb": traceback.format_exc()})
        (OUT / "report.json").write_text(json.dumps(fault, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(fault, ensure_ascii=False, indent=2))
        return 2

    try:
        fault["stage"] = "detect"
        # 默认：A 双图地标 + B 核对 + D 尺度门；ACT_STEREO_SEPARATE=1 回退分次
        use_pair = os.environ.get("ACT_STEREO_SEPARATE", "").strip() != "1"
        if use_pair:
            loc = localize_stereo_correspondence(
                lift_jpeg, wrist_jpeg, TARGET, lift_wh=(W, H), wrist_wh=(W, H)
            )
            pair = loc.get("pair") or {}
            lift_det = pair.get("lift") or {"found": False}
            wrist_det = pair.get("wrist") or {"found": False}
            fault["stereo_pair"] = {
                "found": loc.get("found"),
                "accept": loc.get("accept"),
                "landmark": loc.get("landmark"),
                "reason": pair.get("reason"),
                "method": loc.get("method"),
                "verify": loc.get("verify"),
                "gates": loc.get("gates"),
                "raw": loc.get("raw"),
            }
            print(
                "stereo_pair",
                json.dumps(
                    {
                        "found": loc.get("found"),
                        "accept": loc.get("accept"),
                        "landmark": loc.get("landmark"),
                        "verify": {
                            "ok": (loc.get("verify") or {}).get("ok"),
                            "model": (loc.get("verify") or {}).get("model"),
                            "elapsed_s": (loc.get("verify") or {}).get("elapsed_s"),
                            "reason": (loc.get("verify") or {}).get("reason"),
                        },
                        "gates": loc.get("gates"),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            if loc.get("found") and not loc.get("accept"):
                fault["faults"].append(
                    {
                        "stage": "detect",
                        "error": "双图未通过核对/软门禁",
                        "verify": loc.get("verify"),
                        "gates": loc.get("gates"),
                    }
                )
        else:
            lift_raw = _vision_request(lift_jpeg, TARGET)
            wrist_raw = _vision_request(wrist_jpeg, TARGET)
            lift_det = _normalize_detection(lift_raw, W, H)
            wrist_det = _normalize_detection(wrist_raw, W, H)
            fault["stereo_pair"] = {"method": "separate_vlm", "forced": True}
        fault["lift_detection"] = lift_det
        fault["wrist_detection"] = wrist_det
        _annotate(OUT / "lift_ann.jpg", lift_jpeg, lift_det, "lift")
        _annotate(OUT / "wrist_ann.jpg", wrist_jpeg, wrist_det, "wrist")
        print("lift_det", json.dumps(lift_det, ensure_ascii=False), flush=True)
        print("wrist_det", json.dumps(wrist_det, ensure_ascii=False), flush=True)
        if not lift_det.get("found"):
            fault["faults"].append({"stage": "detect", "camera": "lift", "error": "目标未找到", "det": lift_det})
        if not wrist_det.get("found"):
            fault["faults"].append({"stage": "detect", "camera": "wrist", "error": "目标未找到", "det": wrist_det})
        if fault["faults"]:
            fault["ok"] = False
            (OUT / "report.json").write_text(json.dumps(fault, ensure_ascii=False, indent=2), encoding="utf-8")
            print("FAIL: detection", flush=True)
            print(json.dumps({"faults": fault["faults"]}, ensure_ascii=False, indent=2))
            return 3
    except Exception as exc:
        fault["faults"].append({"stage": "detect", "error": str(exc), "tb": traceback.format_exc()})
        (OUT / "report.json").write_text(json.dumps(fault, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(fault, ensure_ascii=False, indent=2))
        return 2

    # 手工展开交会，失败也能留下几何日志
    fault["stage"] = "triangulate_geometry"
    try:
        lift_k, lift_dist = _load_camera(LIFT_K_PATH)
        left_k, left_dist = _load_camera(LEFT_K_PATH)
        ray_lift_cam = pixel_to_ray(lift_k, lift_dist, lift_det["pixel_center"])
        ray_lift = R_lift @ ray_lift_cam
        ray_wrist_cam = pixel_to_ray(left_k, left_dist, wrist_det["pixel_center"])
        ray_wrist = T_wrist[:3, :3] @ ray_wrist_cam
        point, residual, t_lift, t_wrist = closest_points_on_rays(
            origin_lift, ray_lift, origin_wrist, ray_wrist
        )
        depth, distance, xyz_cam = _camera_depth(T_wrist, point)
        gates = _gate_checks(t_lift, t_wrist, residual, depth)
        failed_gates = [g for g in gates if not g["ok"]]
        geom = {
            "lift_uv": lift_det["pixel_center"],
            "wrist_uv": wrist_det["pixel_center"],
            "ray_lift_cam": ray_lift_cam.tolist(),
            "ray_lift_id1": ray_lift.tolist(),
            "ray_wrist_cam": ray_wrist_cam.tolist(),
            "ray_wrist_id1": ray_wrist.tolist(),
            "dot_rays": float(np.dot(ray_lift / np.linalg.norm(ray_lift), ray_wrist / np.linalg.norm(ray_wrist))),
            "point_id1_m": point.tolist(),
            "point_id1_mm": (point * 1000).round(1).tolist(),
            "t_lift_m": t_lift,
            "t_wrist_m": t_wrist,
            "residual_m": residual,
            "residual_mm": residual * 1000,
            "wrist_depth_m": depth,
            "wrist_distance_m": distance,
            "target_in_wrist_camera_m": xyz_cam.tolist(),
            "gates": gates,
            "failed_gates": [g["name"] for g in failed_gates],
        }
        fault["geometry"] = geom
        print(
            f"geom t_lift={t_lift:.3f}m t_wrist={t_wrist:.3f}m "
            f"residual={residual*1000:.1f}mm depth={depth*1000:.0f}mm "
            f"failed_gates={geom['failed_gates']}",
            flush=True,
        )
        for g in gates:
            mark = "OK" if g["ok"] else "FAIL"
            print(f"  gate[{mark}] {g['name']}: {g['value_m']} vs {g['threshold_m']} — {g['detail']}", flush=True)
    except Exception as exc:
        fault["faults"].append(
            {"stage": "triangulate_geometry", "error": str(exc), "tb": traceback.format_exc()}
        )
        (OUT / "report.json").write_text(json.dumps(fault, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(fault, ensure_ascii=False, indent=2))
        return 1

    fault["stage"] = "official_triangulate"
    try:
        report = triangulate_lift_wrist(q, lift_det["pixel_center"], wrist_det["pixel_center"])
        fault["official"] = {
            "ok": True,
            "method": report.get("method"),
            "wrist_depth_m": report.get("wrist_depth_m"),
            "wrist_distance_m": report.get("wrist_distance_m"),
            "ray_residual_m": report.get("ray_residual_m"),
            "t_lift_m": report.get("t_lift_m"),
            "t_wrist_m": report.get("t_wrist_m"),
            "lift_extrinsic_source": report.get("lift_extrinsic_source"),
            "target_id1_m": report.get("target_id1_m"),
        }
        fault["ok"] = True
        text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        Path("/tmp/alohamini_target_range.json").write_text(text, encoding="utf-8")
        Path.home().joinpath(".cache/lerobot").mkdir(parents=True, exist_ok=True)
        Path.home().joinpath(".cache/lerobot/target_range.json").write_text(text, encoding="utf-8")
        print("OFFICIAL SUCCESS", flush=True)
        print(json.dumps(fault["official"], ensure_ascii=False, indent=2), flush=True)
    except Exception as exc:
        fault["official"] = {"ok": False, "error": str(exc)}
        fault["ok"] = False
        fault["faults"].append(
            {
                "stage": "official_triangulate",
                "error": str(exc),
                "failed_gates": fault.get("geometry", {}).get("failed_gates"),
                "hint": (
                    "几何交会已算出点，但官方门槛拒绝。"
                    "对照 geometry.gates；常见是 t_wrist<80mm + lift_ext=model_extrinsics。"
                ),
            }
        )
        print("OFFICIAL FAIL:", exc, flush=True)

    fault["elapsed_s"] = round(time.time() - started, 2)
    (OUT / "report.json").write_text(json.dumps(fault, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"report -> {OUT / 'report.json'}", flush=True)
    return 0 if fault["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
