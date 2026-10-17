#!/usr/bin/env python3
"""Annotate wrist approach_final: switch track UV vs model tip UV vs optical center."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from visual_approach import load_wrist_calibration

SRC = Path("/tmp/lift_to_left_view_debug/approach_final.jpg")
OUT = Path("/tmp/lift_to_left_view_debug/tip_vs_switch_annotate.jpg")

# 本轮结束时跟踪到的开关中心（日志 final_pixel）
SWITCH_UV = (327.0, 282.0)
# 爪尖相画面伺服目标（水平锁光心 + v+50）
TIP_PHASE_TARGET = (320.0, 290.0)


def project_ee_point(K: np.ndarray, T_ee2cam: np.ndarray, p_ee_xyz) -> tuple[float, float, np.ndarray]:
    p_ee = np.array([p_ee_xyz[0], p_ee_xyz[1], p_ee_xyz[2], 1.0], dtype=float)
    p_cam = T_ee2cam @ p_ee
    if float(p_cam[2]) <= 1e-6:
        return float("nan"), float("nan"), p_cam[:3]
    u = float(K[0, 0] * p_cam[0] / p_cam[2] + K[0, 2])
    v = float(K[1, 1] * p_cam[1] / p_cam[2] + K[1, 2])
    return u, v, p_cam[:3].copy()


def main() -> None:
    img = cv2.imread(str(SRC))
    if img is None:
        raise SystemExit(f"missing {SRC}")
    h, w = img.shape[:2]
    K, T = load_wrist_calibration()

    u0, v0, p0 = project_ee_point(K, T, (0.0, 0.0, 0.0))
    u3, v3, p3 = project_ee_point(K, T, (0.03, 0.0, 0.0))

    optical = (w / 2.0, h / 2.0)
    out = img.copy()

    def circle(pt, color, label, r=18):
        if pt[0] != pt[0] or pt[1] != pt[1]:
            return
        x, y = int(round(pt[0])), int(round(pt[1]))
        x = int(np.clip(x, 0, w - 1))
        y = int(np.clip(y, 0, h - 1))
        cv2.circle(out, (x, y), r, color, 3)
        cv2.circle(out, (x, y), 4, color, -1)
        cv2.putText(
            out,
            label,
            (min(x + 12, w - 180), max(y - 12, 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )

    cx, cy = int(optical[0]), int(optical[1])
    cv2.drawMarker(out, (cx, cy), (200, 200, 200), cv2.MARKER_CROSS, 24, 2)

    circle(SWITCH_UV, (0, 255, 0), "SWITCH")
    circle((u0, v0), (0, 0, 255), "TIP(model)")
    circle((u3, v3), (0, 165, 255), "TIP+3cm")
    circle(TIP_PHASE_TARGET, (0, 255, 255), "SERVO_TARGET")

    if u0 == u0:
        cv2.line(out, (int(SWITCH_UV[0]), 0), (int(SWITCH_UV[0]), h - 1), (0, 255, 0), 1)
        cv2.line(out, (int(u0), 0), (int(u0), h - 1), (0, 0, 255), 1)

    du = float(SWITCH_UV[0] - u0) if u0 == u0 else float("nan")
    info = {
        "image": str(SRC),
        "image_wh": [w, h],
        "optical_uv": list(optical),
        "switch_track_uv": list(SWITCH_UV),
        "tip_model_uv": [u0, v0],
        "tip_ahead3cm_uv": [u3, v3],
        "servo_target_uv": list(TIP_PHASE_TARGET),
        "switch_minus_tip_u_px": du,
        "handeye_tip_in_cam_mm": (p0 * 1000).tolist(),
        "explain": (
            "IBVS only tracks the SWITCH blob and drives it toward SERVO_TARGET. "
            "It never detects the claw tip in the image. Horizontal lock assumes tip "
            "shares optical-axis u; if real tip is left of that, tip hits left of switch."
        ),
    }
    cv2.putText(
        out,
        f"switch_u - tip_u = {du:+.0f}px  (green vs red vertical lines)",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        "GREEN=switch  RED=tip(model)  YELLOW=where IBVS aims",
        (16, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(OUT), out)
    Path("/tmp/lift_to_left_view_debug/tip_vs_switch_annotate.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
