#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

sys.path.insert(0, str(Path.home() / "lerobot_alohamini_lite/src"))
from lerobot.cerebellum.robot_model import AlohaMiniRobotModel

q_deg = np.array([15.1, 65.0, 3.8, -71.3, -3.7, 5.2, 30.0])
q_rad = np.radians(q_deg)

robot = AlohaMiniRobotModel()
all_T = robot.forward_kinematics(q_rad, return_all=True)

positions = []
frames = []
for T in all_T:
    positions.append(T[:3, 3].copy())
    frames.append(T[:3, :3].copy())
positions = np.array(positions)

fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection="3d")

color_link = "#2E86AB"
color_joint = "#A23B72"
color_base = "#F18F01"

for i in range(len(positions) - 1):
    p1 = positions[i]
    p2 = positions[i + 1]
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color=color_link, linewidth=4, zorder=3)

joint_names = ["J1:pan", "J2:lift", "J3:elbow", "J4:flex", "J7:yaw", "J5:roll", "claw tip", "ID6 gripper"]
for i, (pos, name) in enumerate(zip(positions, joint_names)):
    color = color_base if i == 0 else color_joint
    size = 80 if i == 0 else 50
    ax.scatter(*pos, color=color, s=size, zorder=5, edgecolors="black", linewidths=0.5)
    offset = 0.015
    ax.text(pos[0] + offset, pos[1] + offset, pos[2] + offset, name, fontsize=9)

axis_len = 0.025
for i, (pos, R) in enumerate(zip(positions, frames)):
    if i % 2 == 0 or i == len(positions) - 1:
        for j, color in enumerate(["r", "g", "b"]):
            direction = R[:, j] * axis_len
            ax.quiver(pos[0], pos[1], pos[2], direction[0], direction[1], direction[2],
                      color=color, arrow_length_ratio=0.3, linewidth=1.5)

ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)")
ax.set_title("AlohaMini Robot Model (measured geometry)\nJoint vector [ID1,2,3,4,5,7]: " + str(np.round(q_deg[:6], 1)) + " deg", fontsize=12)

max_range = np.array([positions[:, 0].max() - positions[:, 0].min(),
                      positions[:, 1].max() - positions[:, 1].min(),
                      positions[:, 2].max() - positions[:, 2].min()]).max() / 2.0
mid_x = (positions[:, 0].max() + positions[:, 0].min()) * 0.5
mid_y = (positions[:, 1].max() + positions[:, 1].min()) * 0.5
mid_z = (positions[:, 2].max() + positions[:, 2].min()) * 0.5
ax.set_xlim(mid_x - max_range, mid_x + max_range)
ax.set_ylim(mid_y - max_range, mid_y + max_range)
ax.set_zlim(mid_z - max_range, mid_z + max_range)

param_text = "Measured geometry (m):\n\n"
param_text += "J1->J2: forward 0.035, up 0.075\n"
param_text += "J2->J3 local: 0.110 along arm, J3 0.030 below its end\n"
param_text += "J2 angle reference: main arm (not servo-center line)\n"
param_text += "J3->J4: 0.135\nJ4->J7: 0.030\nJ7->J5: 0.055\n"
param_text += "J5->claw tip: 0.110; claw body: 0.090\n"
param_text += "physical chain: 1 -> 2 -> 3 -> 4 -> 7 -> 5 -> claw\n"

fig.text(0.02, 0.02, param_text, fontsize=8, family="monospace", verticalalignment="bottom",
         bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.5))

plt.tight_layout()
save_path = "/mnt/c/Users/lenovo/Desktop/robot_model_CORRECTED.png"
plt.savefig(save_path, dpi=200, bbox_inches="tight")
print(f"Saved to: {save_path}")
