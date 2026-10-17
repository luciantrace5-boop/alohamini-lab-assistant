#!/usr/bin/env python3
"""拍腕相机，标定闭合爪尖像素（FK 投影 + 视觉）。"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
from raise_and_wave_left_arm import LeftArmInterface
from target_range import wrist_camera_pose
from test_analytic_ibvs import CAMERA_DEVICE, CAMERA_HEIGHT, CAMERA_WIDTH, LEFT_ARM_PORT
from vision_scene_analyzer import capture_jpeg
from visual_approach import (
    TIP_UV_BIAS_PX,
    load_wrist_calibration,
    optical_center_uv,
    tip_aim_uv_from_model,
    tip_phase_target_uv,
)

OUT = Path("/tmp/tip_uv_calib")


def _mark(ann, uv, color, label: str) -> None:
    u, v = int(round(float(uv[0]))), int(round(float(uv[1])))
    cv2.drawMarker(ann, (u, v), color, cv2.MARKER_CROSS, 24, 2)
    cv2.circle(ann, (u, v), 8, color, 2)
    cv2.putText(ann, label, (u + 10, max(18, v - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def _vision_tip_uv(jpeg: bytes, width: int, height: int) -> dict:
    url = os.environ.get("VISION_API_URL", "").rstrip("/")
    key = os.environ.get("VISION_API_KEY", "")
    model = os.environ.get("VISION_MODEL", "")
    if not url or not key or not model:
        raise RuntimeError("缺少 VISION_API_URL/KEY/MODEL")
    endpoint = url if url.endswith("/chat/completions") else f"{url}/chat/completions"
    b64 = base64.b64encode(jpeg).decode("ascii")
    prompt = (
        f"这是机械臂腕相机画面，分辨率 {width}x{height}。"
        "请找出**闭合夹爪的爪尖**（两指黑色防滑垫最前端重叠/接触点，通常在画面偏下）。"
        "不要把开关、旋钮、光纤口当爪尖。"
        '只返回 JSON：{"found":true/false,"tip_uv":[u,v],"reason":"..."}；'
        "u,v 为像素坐标。"
    )
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 300,
        "stream": False,
        "enable_thinking": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"},
                    },
                ],
            }
        ],
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=float(os.environ.get("VISION_API_TIMEOUT", "120"))) as resp:
        api = json.loads(resp.read().decode("utf-8"))
    content = api["choices"][0]["message"].get("content") or ""
    if isinstance(content, list):
        content = "".join(str(x.get("text", "")) for x in content if isinstance(x, dict))
    text = str(content).strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise RuntimeError(f"视觉未返回 JSON: {text[:200]}")
    return json.loads(text[start : end + 1])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    jpeg = capture_jpeg(CAMERA_DEVICE, CAMERA_WIDTH, CAMERA_HEIGHT)
    arr = np.frombuffer(jpeg, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("腕相机解码失败")

    raw_path = OUT / "wrist_raw.jpg"
    cv2.imwrite(str(raw_path), frame)
    h, w = frame.shape[:2]
    K, T_ee2cam = load_wrist_calibration()
    optical = optical_center_uv(K, w, h)
    manual = tip_phase_target_uv(w, h, K)  # may already pick cache if present
    # force pure principal+bias for comparison
    optical_bias = np.array(
        [float(optical[0]), float(np.clip(optical[1] + TIP_UV_BIAS_PX, 8.0, h - 9.0))],
        dtype=float,
    )
    model_uv, model_meta = tip_aim_uv_from_model(K, T_ee2cam, w, h)

    q = None
    try:
        arm = LeftArmInterface(port=LEFT_ARM_PORT)
        arm.connect()
        q = arm.get_joint_positions().astype(float)
        arm.disconnect()
    except Exception as exc:
        print(f"arm read skip: {exc}", flush=True)

    proj = None
    if q is not None:
        robot = AlohaMiniRobotModel()
        tip, _ = robot.press_tip_pose(np.radians(q))
        T_cam, _, _ = wrist_camera_pose(q)
        p_cam = np.linalg.inv(T_cam) @ np.append(tip, 1.0)
        if float(p_cam[2]) > 1e-3:
            u = float(K[0, 0] * p_cam[0] / p_cam[2] + K[0, 2])
            v = float(K[1, 1] * p_cam[1] / p_cam[2] + K[1, 2])
            proj = {
                "u": u,
                "v": v,
                "p_cam_m": [float(p_cam[0]), float(p_cam[1]), float(p_cam[2])],
                "tip_id1_m": tip.tolist(),
            }

    vision_note: dict | None = None
    vision_uv = None
    try:
        vision_note = _vision_tip_uv(jpeg, w, h)
        if vision_note.get("found") and vision_note.get("tip_uv"):
            vu, vv = float(vision_note["tip_uv"][0]), float(vision_note["tip_uv"][1])
            if 8.0 <= vu <= (w - 9.0) and 8.0 <= vv <= (h - 9.0):
                vision_uv = [vu, vv]
            else:
                vision_note["rejected"] = f"tip_uv out of bounds for {w}x{h}"
                vision_uv = None
    except Exception as exc:
        vision_note = {"error": str(exc)}

    ann = frame.copy()
    _mark(ann, optical, (0, 255, 255), "optical")
    _mark(ann, optical_bias, (255, 0, 255), f"bias_v+{int(TIP_UV_BIAS_PX)}")
    _mark(ann, model_uv, (0, 165, 255), "model_right0")
    if proj is not None:
        _mark(ann, (proj["u"], proj["v"]), (0, 255, 0), "fk_press_tip")
    if vision_uv is not None:
        _mark(ann, vision_uv, (255, 255, 0), "vision_tip")

    if vision_uv is not None:
        chosen, chosen_src = vision_uv, "vision"
    elif proj is not None:
        chosen, chosen_src = [proj["u"], proj["v"]], "fk_press_tip"
    else:
        chosen, chosen_src = optical_bias.tolist(), "manual_v_bias"

    ann_path = OUT / "wrist_tip_annotated.jpg"
    cv2.imwrite(str(ann_path), ann)
    cache = {
        "tip_uv": [float(chosen[0]), float(chosen[1])],
        "source": chosen_src,
        "image_wh": [w, h],
        "updated_at": time.time(),
    }
    Path("/tmp/alohamini_tip_uv.json").write_text(
        json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    Path.home().joinpath(".cache/lerobot").mkdir(parents=True, exist_ok=True)
    Path.home().joinpath(".cache/lerobot/tip_uv.json").write_text(
        json.dumps(cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    report = {
        "image_wh": [w, h],
        "optical_uv": optical.tolist(),
        "optical_bias_uv": optical_bias.tolist(),
        "model_right0_uv": model_uv.tolist(),
        "model_meta": model_meta,
        "fk_press_tip_uv": proj,
        "vision": vision_note,
        "chosen_tip_uv": cache,
        "q_deg": None if q is None else q.tolist(),
        "raw": str(raw_path),
        "annotated": str(ann_path),
    }
    (OUT / "tip_uv_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
