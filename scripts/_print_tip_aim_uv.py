#!/usr/bin/env python3
from visual_approach import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    load_wrist_calibration,
    tip_aim_uv_from_model,
)

K, T = load_wrist_calibration()
uv, meta = tip_aim_uv_from_model(K, T, CAMERA_WIDTH, CAMERA_HEIGHT)
cx, cy = CAMERA_WIDTH / 2.0, CAMERA_HEIGHT / 2.0
print("optical", [cx, cy])
print("tip_aim_uv", uv.tolist())
print("delta_uv", [float(uv[0] - cx), float(uv[1] - cy)])
print("meta", meta)
print("T_ee2cam_t_mm", (T[:3, 3] * 1000).tolist())
