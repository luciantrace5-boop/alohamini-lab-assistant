#!/usr/bin/env python3
"""
根据 robot_model.py 的 DH 参数画出 AlohaMini 机械臂 3D 示意图
保存为 PNG 到桌面工作记录文件夹
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

sys.path.insert(0, str(Path.home() / "lerobot_alohamini_lite/src"))
from lerobot.cerebellum.robot_model import AlohaMiniRobotModel, DHLink

# 典型关节角（度）—— 用于可视化
q_deg = np.array([15.1, 65.0, 3.8, -71.3, -3.7, 5.2, 30.0])
q_rad = np.radians(q_deg)

robot = AlohaMiniRobotModel()
all_T = robot.forward_kinematics(q_rad, return_all=True)

# 提取每个关节的位置和姿态
positions = []
frames = []
for T in all_T:
    positions.append(T[:3, 3].copy())
    frames.append(T[:3, :3].copy())

positions = np.array(positions)  # (N, 3)

fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection='3d')

# 连杆颜色
color_link = '#2E86AB'
color_joint = '#A23B72'
color_base = '#F18F01'

# 画连杆
for i in range(len(positions) - 1):
    p1 = positions[i]
    p2 = positions[i + 1]
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]],
            color=color_link, linewidth=4, zorder=3)

# 画关节点和标签
joint_names = ['Base', 'J1:shoulder_pan', 'J2:shoulder_lift', 'J3:elbow_flex',
               'J4:wrist_flex', 'J5:wrist_yaw', 'J6:wrist_roll', 'J7:gripper']

for i, (pos, name) in enumerate(zip(positions, joint_names)):
    color = color_base if i == 0 else color_joint
    size = 80 if i == 0 else 50
    ax.scatter(*pos, color=color, s=size, zorder=5, edgecolors='black', linewidths=0.5)

    # 标签偏移，避免重叠
    offset = 0.015
    ax.text(pos[0] + offset, pos[1] + offset, pos[2] + offset, name, fontsize=9)

# 画坐标系（RGB = XYZ）
axis_len = 0.025
for i, (pos, R) in enumerate(zip(positions, frames)):
    # 每两个关节画一次坐标系，避免太密
    if i % 2 == 0 or i == len(positions) - 1:
        for j, (color, label) in enumerate(zip(['r', 'g', 'b'], ['X', 'Y', 'Z'])):
            direction = R[:, j] * axis_len
            ax.quiver(pos[0], pos[1], pos[2],
                      direction[0], direction[1], direction[2],
                      color=color, arrow_length_ratio=0.3, linewidth=1.5)

# 设置视角
ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_zlabel('Z (m)')
ax.set_title('AlohaMini Robot Model (from DH params)\n'
             f'Joint angles: {np.round(q_deg[:6], 1)} deg', fontsize=12)

# 等比例
max_range = np.array([positions[:, 0].max() - positions[:, 0].min(),
                      positions[:, 1].max() - positions[:, 1].min(),
                      positions[:, 2].max() - positions[:, 2].min()]).max() / 2.0
mid_x = (positions[:, 0].max() + positions[:, 0].min()) * 0.5
mid_y = (positions[:, 1].max() + positions[:, 1].min()) * 0.5
mid_z = (positions[:, 2].max() + positions[:, 2].min()) * 0.5
ax.set_xlim(mid_x - max_range, mid_x + max_range)
ax.set_ylim(mid_y - max_range, mid_y + max_range)
ax.set_zlim(mid_z - max_range, mid_z + max_range)

# 添加DH参数表
param_text = "DH Parameters (Modified DH, Craig convention):\n\n"
param_text += "Joint       theta    d(m)     a(m)     alpha(rad)\n"
param_text += "-" * 50 + "\n"
for link in robot.links:
    param_text += f"{link.name:<12} {link.theta:+.3f}  {link.d:+.3f}   {link.a:+.3f}   {link.alpha:+.4f}\n"

fig.text(0.02, 0.02, param_text, fontsize=8, family='monospace',
         verticalalignment='bottom',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()

# 保存到桌面工作记录文件夹
save_dir = Path.home() / "Desktop/AlohaMini_项目工作日志"
save_dir.mkdir(parents=True, exist_ok=True)
save_path = save_dir / "robot_model_visualization.png"
plt.savefig(save_path, dpi=200, bbox_inches='tight')
print(f"Saved to: {save_path}")
