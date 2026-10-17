#!/usr/bin/env python3
"""
IBVS 解析法纯模拟验证 —— 定位 elbow_flex 方向不收敛的根因
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.home() / "lerobot_alohamini_lite/src"))
from lerobot.cerebellum.robot_model import AlohaMiniRobotModel

# 参数
K = np.array([[377.0,   0.0, 303.2],
              [  0.0, 403.1, 307.3],
              [  0.0,   0.0,   1.0]])

fx, fy = K[0,0], K[1,1]
cx, cy = K[0,2], K[1,2]
Z = 0.15

# 典型关节角（度）
q_deg = np.array([15.1, 65.0, 3.8, -71.3, -3.7, 5.2, 30.0])

TEST_POINTS = {
    "center":       (320, 240),
    "top-left":     (100, 100),
    "top-right":    (540, 100),
    "bottom-left":  (100, 380),
    "bottom-right": (540, 380),
    "left-mid":     (50,  240),
    "right-mid":    (590, 240),
    "top-mid":      (320, 50),
    "bottom-mid":   (320, 430),
}

def adjoint_matrix(T):
    R = T[:3, :3]
    p = T[:3, 3]
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[3:, 3:] = R
    pxR = np.array([[0, -p[2], p[1]],
                    [p[2], 0, -p[0]],
                    [-p[1], p[0], 0]]) @ R
    Ad[3:, :3] = pxR
    return Ad

def interaction_matrix(uv, Z, fx, fy, cx, cy):
    u, v = uv
    x = (u - cx) / fx
    y = -(v - cy) / fy
    L_norm = np.array([
        [-1.0/Z, 0.0,     x/Z,  x*y,       -(1 + x*x),  y     ],
        [0.0,    -1.0/Z,  y/Z,  1 + y*y,   -x*y,        -x    ],
    ])
    L_pixel = np.diag([fx, -fy]) @ L_norm
    return L_pixel

def compute_jacobian_chain(q_deg, K, T_ee2cam, Z):
    fx, fy = K[0,0], K[1,1]
    cx, cy = K[0,2], K[1,2]
    robot = AlohaMiniRobotModel()
    q_rad = np.radians(q_deg[:6])
    J_robot = robot.geometric_jacobian(q_rad)
    T_base2ee = robot.forward_kinematics(q_rad, return_all=False)
    T_ee2base = np.linalg.inv(T_base2ee)
    Ad_ee2base = adjoint_matrix(T_ee2base)
    J_robot_ee = Ad_ee2base @ J_robot
    Ad_ee2cam = adjoint_matrix(T_ee2cam)
    J_cam = Ad_ee2cam @ J_robot_ee
    uv = np.array([cx, cy])
    L_e = interaction_matrix(uv, Z, fx, fy, cx, cy)
    J_image = L_e @ J_cam
    return {
        "J_robot": J_robot,
        "T_base2ee": T_base2ee,
        "T_ee2base": T_ee2base,
        "Ad_ee2base": Ad_ee2base,
        "J_robot_ee": J_robot_ee,
        "Ad_ee2cam": Ad_ee2cam,
        "J_cam": J_cam,
        "L_e": L_e,
        "J_image": J_image,
    }

def compute_dq(J_image, error, lamb=0.3):
    JJT = J_image @ J_image.T
    inv_term = np.linalg.inv(JJT + lamb**2 * np.eye(2))
    dq = J_image.T @ inv_term @ error
    return dq

def main():
    print("=" * 80)
    print("  IBVS 解析法纯模拟验证 —— elbow_flex 方向问题定位")
    print("=" * 80)

    handeye_path = Path.home() / ".cache/lerobot/hand_eye_calibration.npz"
    if not handeye_path.exists():
        print(f"手眼标定文件不存在: {handeye_path}")
        sys.exit(1)

    data = np.load(handeye_path)
    T_ee2cam = data["T_ee2cam"]

    print(f"\n输入参数:")
    print(f"   关节角(度): {np.round(q_deg[:6], 1)}")
    print(f"   内参: fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")
    print(f"   深度Z: {Z*100:.0f}cm")
    print(f"   T_ee2cam (末端->相机):")
    print(f"     旋转:\n{T_ee2cam[:3, :3]}")
    print(f"     平移: {T_ee2cam[:3, 3]} (m)")

    print("\n" + "=" * 80)
    print("  第一步: Jacobian 计算链拆解")
    print("=" * 80)

    chain = compute_jacobian_chain(q_deg, K, T_ee2cam, Z)
    J_image = chain["J_image"]

    print(f"\n几何雅可比 J_robot (base坐标系, 6x7):")
    print(np.round(chain["J_robot"], 4))

    print(f"\n末端位姿 T_base2ee:")
    print(np.round(chain["T_base2ee"], 4))

    print(f"\n几何雅可比 J_robot_ee (ee坐标系, 6x7):")
    print(np.round(chain["J_robot_ee"], 4))

    print(f"\n相机坐标系雅可比 J_cam (cam坐标系, 6x7):")
    print(np.round(chain["J_cam"], 4))

    print(f"\n交互矩阵 L_e (2x6):")
    print(np.round(chain["L_e"], 4))

    print(f"\n最终图像雅可比 J_image (2x7):")
    print(np.round(J_image, 4))

    print("\n" + "=" * 80)
    print("  第二步: 不同误差方向下的关节速度 dq (重点观察 elbow_flex)")
    print("=" * 80)

    target_uv = np.array([cx, cy])

    print(f"\n目标中心: ({cx:.0f}, {cy:.0f})")
    print(f"{'测试位置':<15} {'目标像素':<12} {'误差(eu,ev)':<18} {'dq(度)':<60} {'elbow_flex':>10}")
    print("-" * 120)

    elbow_signs = []
    for name, (u, v) in TEST_POINTS.items():
        p = np.array([u, v], dtype=np.float32)
        error = target_uv - p

        q_rad = np.radians(q_deg[:6])
        robot = AlohaMiniRobotModel()
        T_base2ee = robot.forward_kinematics(q_rad, return_all=False)
        T_ee2base = np.linalg.inv(T_base2ee)
        J_robot = robot.geometric_jacobian(q_rad)
        Ad_ee2base = adjoint_matrix(T_ee2base)
        J_robot_ee = Ad_ee2base @ J_robot
        Ad_ee2cam = adjoint_matrix(T_ee2cam)
        J_cam = Ad_ee2cam @ J_robot_ee
        L_e = interaction_matrix(p, Z, fx, fy, cx, cy)
        J_img = L_e @ J_cam

        dq = compute_dq(J_img, error, lamb=0.3)
        dq_deg = np.degrees(dq)
        elbow_signs.append(dq_deg[2])

        elbow_flex_sign = "+" if dq_deg[2] > 0 else ("-" if dq_deg[2] < 0 else "0")
        dq_str = ", ".join([f"{v:+.2f}" for v in dq_deg[:6]])
        print(f"{name:<15} ({u:3d},{v:3d})     ({error[0]:+6.1f},{error[1]:+6.1f})     {dq_str:<60} {elbow_flex_sign:>10}")

    print("\n" + "=" * 80)
    print("  第三步: elbow_flex 列的深入分析")
    print("=" * 80)

    uv_center = np.array([cx, cy])
    L_e_center = interaction_matrix(uv_center, Z, fx, fy, cx, cy)
    J_img_center = L_e_center @ chain["J_cam"]

    print(f"\nJ_image 第2列 (elbow_flex) = [{J_img_center[0,2]:+.4f}, {J_img_center[1,2]:+.4f}]")
    print(f"含义: elbow_flex +1度 -> 像素变化 (du={J_img_center[0,2]:+.2f}, dv={J_img_center[1,2]:+.2f})")

    j2_cam = chain["J_cam"][:, 2]
    print(f"\nelbow_flex 在相机坐标系下的 6D 速度 J_cam[:,2]:")
    print(f"  线速度: [{j2_cam[0]:+.4f}, {j2_cam[1]:+.4f}, {j2_cam[2]:+.4f}]")
    print(f"  角速度: [{j2_cam[3]:+.4f}, {j2_cam[4]:+.4f}, {j2_cam[5]:+.4f}]")

    print(f"\nelbow_flex 各速度分量对像素的贡献 (du, dv):")
    labels = ["Vx", "Vy", "Vz", "Wx", "Wy", "Wz"]
    for j, label in enumerate(labels):
        c = L_e_center[:, j] * j2_cam[j]
        print(f"  {label}: ({c[0]:+.4f}, {c[1]:+.4f})")

    print("\n" + "=" * 80)
    print("  第四步: J_image 各列的范数与方向")
    print("=" * 80)

    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex",
                   "wrist_flex", "wrist_yaw", "wrist_roll", "gripper"]

    print(f"\n{'关节':<15} {'||J_col||':>10} {'方向角(deg)':>12} {'du/dθ':>10} {'dv/dθ':>10}")
    print("-" * 65)
    for i, name in enumerate(joint_names):
        col = J_img_center[:, i]
        norm = np.linalg.norm(col)
        angle = np.degrees(np.arctan2(col[1], col[0]))
        print(f"{name:<15} {norm:>10.4f} {angle:>12.1f} {col[0]:>+10.4f} {col[1]:>+10.4f}")

    print("\n" + "=" * 80)
    print("  第五步: 如果手眼标定 T_ee2cam 是单位矩阵")
    print("=" * 80)

    T_eye = np.eye(4)
    chain_eye = compute_jacobian_chain(q_deg, K, T_eye, Z)
    J_img_eye = chain_eye["J_image"]

    print(f"\n假设 T_ee2cam = I 时的 J_image (2x7):")
    print(np.round(J_img_eye, 4))

    print(f"\n{'关节':<15} {'||J_col||':>10} {'方向角(deg)':>12} {'du/dθ':>10} {'dv/dθ':>10}")
    print("-" * 65)
    for i, name in enumerate(joint_names):
        col = J_img_eye[:, i]
        norm = np.linalg.norm(col)
        angle = np.degrees(np.arctan2(col[1], col[0]))
        print(f"{name:<15} {norm:>10.4f} {angle:>12.1f} {col[0]:>+10.4f} {col[1]:>+10.4f}")

    print("\n" + "=" * 80)
    print("  结论与诊断")
    print("=" * 80)

    all_same_sign = all(s >= 0 for s in elbow_signs) or all(s <= 0 for s in elbow_signs)

    print(f"\n elbow_flex 在所有测试点的 dq 值: {np.round(elbow_signs, 4)}")
    if all_same_sign:
        print(f"\n 确认问题: elbow_flex 的 dq 符号在所有误差方向下一致!")
        print(f"     这意味着无论目标在画面哪个位置，elbow_flex 都朝同一个方向转动。")
        print(f"\n 可能原因分析:")
        print(f"   1. J_image[:,2] 与误差方向的内积始终同号")
        print(f"   2. T_ee2cam 的手眼标定旋转矩阵可能有误")
        print(f"   3. DH参数 alpha 符号错误")
        print(f"   4. 深度Z估计与实际不符")
    else:
        print(f"\n 模拟显示 elbow_flex 符号会随误差方向变化，数学模型本身没问题。")
        print(f"    问题可能在硬件执行层面（ID映射、电机方向、标定参数等）。")

if __name__ == "__main__":
    main()
