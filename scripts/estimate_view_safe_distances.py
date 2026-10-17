#!/usr/bin/env python3
"""根据现有几何/程序常量，估算「双目可视距离带」与「臂安全接近距离」。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from lerobot.cerebellum.robot_model import AlohaMiniRobotModel


def fov(path: Path, w: int = 640, h: int = 480) -> tuple[float, float]:
    data = np.load(path)
    K = data["K"]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    return (
        float(2 * np.degrees(np.arctan(w / (2 * fx)))),
        float(2 * np.degrees(np.arctan(h / (2 * fy)))),
    )


def main() -> int:
    home = Path.home()
    lift_hfov, lift_vfov = fov(home / ".cache/lerobot/lift_camera_intrinsics.npz")
    wrist_hfov, wrist_vfov = fov(home / ".cache/lerobot/camera_intrinsics.npz")
    m = AlohaMiniRobotModel()
    chain = (
        m.J2_TO_J3_CENTERLINE_LENGTH
        + m.J3_TO_J4
        + m.J4_TO_J7
        + m.J7_TO_J5
        + m.J5_TO_CLAW_TIP
    )
    claw_clear = 0.25 * float(m.J5_TO_CLAW_TIP)
    # 程序里已用的经验数
    observe_wrist_depth = 0.22  # visual_approach DEFAULT / approach-target-depth
    nominal_seed = 0.40  # lift_camera_to_left_view --nominal-range-m
    stereo_min, stereo_max = 0.10, 1.20
    motion_baseline = 0.020
    reach_budget = chain * 0.55

    # 双目：升降在左后下，腕在臂端。基线大致 |Y|≈165mm + 臂伸展。
    # 经验：太近(<~25cm) 腕常出画/交会到相机后方；太远(>~70cm) 框小、双目残差大。
    d_view_lo = 0.30
    d_view_hi = 0.55
    d_view_pref = 0.40
    # 安全接近：爪尖空隙 + 一点余量；底盘送到臂可用预算内
    d_safe_touch = claw_clear + 0.010  # ~35mm 量级，贴合前
    d_chassis_stop = max(reach_budget, 0.18)  # 底盘停在臂还能自己贴上的距离

    print("=== 相机视场 ===")
    print(f"lift  HFOV={lift_hfov:.1f}° VFOV={lift_vfov:.1f}°")
    print(f"wrist HFOV={wrist_hfov:.1f}° VFOV={wrist_vfov:.1f}°")
    print("lift 相对 ID1 mm:", (np.asarray(m.LIFT_CAMERA_POSITION_FROM_LEFT_ID1_M) * 1000).round(1))
    print()
    print("=== 臂几何 ===")
    print(f"连杆串到爪尖 ≈ {chain*1000:.0f} mm")
    print(f"可用臂预算(×0.55) ≈ {reach_budget*1000:.0f} mm  ← approach_touch")
    print(f"爪尖安全空隙 ≈ {claw_clear*1000:.0f} mm  ← visual_approach")
    print()
    print("=== 程序已有深度相关常量 ===")
    print(f"观察/名义种子 {nominal_seed*1000:.0f} mm；靠近参考腕深 {observe_wrist_depth*1000:.0f} mm")
    print(f"交会有效深度带 [{stereo_min*1000:.0f}, {stereo_max*1000:.0f}] mm；运动基线≥{motion_baseline*1000:.0f} mm")
    print()
    print("=== 建议固定流程距离带（综合几何+既往实机）===")
    print(f"D_view  双相机同看 / 锁 3D：优先 {d_view_pref*1000:.0f} mm，可接受 [{d_view_lo*1000:.0f}, {d_view_hi*1000:.0f}] mm")
    print(f"D_chassis 底盘靠近停点：约 {d_chassis_stop*1000:.0f} mm（进入臂可贴预算）")
    print(f"D_safe   爪尖贴合前空隙：约 {d_safe_touch*1000:.0f} mm（再短按，不靠重新找）")
    print()
    print("流程：站在 D_view → 观察位腕也看见 → 双目/运动交会写入 target_range")
    print("      → 底盘收到 D_chassis（目标保持已知 3D）→ 臂贴到 D_safe → 电流确认后短按")
    print("丢失画面后仍读 /tmp/alohamini_target_range.json，禁止再假定 20/40/60cm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
