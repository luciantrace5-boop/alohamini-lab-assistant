#!/usr/bin/env python3
"""在锁定姿态上，用机械臂模型看 ID3/ID4 把相机和爪尖带到哪。"""
from __future__ import annotations

import numpy as np

from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
from target_range import wrist_camera_pose
from visual_approach import load_wrist_calibration, project_locked_target_uv

Q0 = np.array([15.65, 107.87, -21.8, -91.34, -0.97, 4.57, -21.19], dtype=float)
Q_END = np.array([21.36, 107.87, -43.96, -71.65, -0.97, 4.48, -21.19], dtype=float)


def main() -> None:
    robot = AlohaMiniRobotModel()
    K, _ = load_wrist_calibration()
    T0, o0, z0 = wrist_camera_pose(Q0)
    tip0, _ = robot.press_tip_pose(np.radians(Q0))
    point = o0 + 0.15 * z0
    uv0 = project_locked_target_uv(Q0, point, K)
    print("start_uv", None if uv0 is None else np.round(uv0, 1))
    print("cam_z", np.round(z0, 3), "tip", np.round(tip0, 4))

    def show(name: str, q: np.ndarray) -> None:
        _, origin, axis = wrist_camera_pose(q)
        tip, _ = robot.press_tip_pose(np.radians(q))
        uv = project_locked_target_uv(q, point, K)
        duv = None if uv is None or uv0 is None else np.round(uv - uv0, 1)
        pitch = float(np.degrees(np.arccos(np.clip(np.dot(z0, axis), -1.0, 1.0))))
        print(
            f"{name}: duv={duv} along_mm={float((origin - o0) @ z0) * 1000:.1f} "
            f"tip_z_mm={(tip[2] - tip0[2]) * 1000:.1f} "
            f"axis_deg={pitch:.2f} cam_z={np.round(axis, 3)}"
        )

    base = Q0.copy()
    for name, dq in (
        ("ID4-2.5", np.array([0, 0, 0, -2.5])),
        ("ID4+2.0", np.array([0, 0, 0, 2.0])),
        ("ID3-1.8", np.array([0, 0, -1.8, 0])),
        ("reach-1.8/+2.0", np.array([0, 0, -1.8, 2.0])),
        ("reach+ID4extra-2.5", np.array([0, 0, -1.8, -0.5])),
    ):
        q = base.copy()
        q[:4] = q[:4] + dq
        show(name, q)
    show("approach_end", Q_END)


if __name__ == "__main__":
    main()
