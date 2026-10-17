#!/usr/bin/env python3
"""
Cerebellum Demo: 机械臂从初始姿态运动到目标姿态

不依赖不稳定的数值IK，而是直接用正向运动学验证目标可达性，
然后在关节空间做平滑插值，展示机械臂的运动过程。

运行方式:
    cd ~/lerobot_alohamini_lite
    source ~/miniconda/etc/profile.d/conda.sh
    conda activate lerobot_alohamini_lite
    python examples/cerebellum/demo_visual_servo_plot.py
"""

import numpy as np

from lerobot.cerebellum import AlohaMiniRobotModel

HAS_MPL = False
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    HAS_MPL = True
except ImportError:
    pass


def find_reachable_target(robot: AlohaMiniRobotModel, max_trials: int = 1000):
    """随机采样关节角，找到一个可达的、有意义的目标位置"""
    np.random.seed(123)
    best_q = None
    best_score = -1

    for _ in range(max_trials):
        # 随机关节角，集中在"前伸指向"的姿态
        q = np.array([
            np.random.uniform(-0.3, 0.3),      # shoulder_pan
            np.random.uniform(0.2, 0.8),       # shoulder_lift (抬起)
            np.random.uniform(-1.2, -0.3),     # elbow_flex (弯曲)
            np.random.uniform(0.2, 0.8),       # wrist_flex
            np.random.uniform(-0.3, 0.3),      # wrist_yaw
            np.random.uniform(-0.3, 0.3),      # wrist_roll
            0.02,                               # gripper
        ])
        q = robot.clip_to_limits(q)
        pos = robot.get_end_effector_pos(q)

        # 评分：希望目标在基座前方(x>0.1)、高度适中(z>0.05)、不太偏(y小)
        if pos[0] < 0.10 or pos[0] > 0.35 or pos[2] < 0.03 or pos[2] > 0.25:
            continue
        if abs(pos[1]) > 0.15:
            continue

        score = pos[0] - abs(pos[1]) + pos[2]  # 前伸、居中、有一定高度
        if score > best_score:
            best_score = score
            best_q = q.copy()

    return best_q


def generate_trajectory(q_start: np.ndarray, q_end: np.ndarray, n_steps: int = 50):
    """关节空间线性插值，生成平滑轨迹"""
    alphas = np.linspace(0, 1, n_steps)
    trajectory = []
    for alpha in alphas:
        q = q_start + alpha * (q_end - q_start)
        trajectory.append(q)
    return np.array(trajectory)


def run_demo():
    print("=" * 60)
    print("Cerebellum Demo: Arm Motion to Target Pose")
    print("=" * 60)
    print()

    robot = AlohaMiniRobotModel()

    # 初始姿态：手臂收回
    q_start = np.array([0.0, 0.8, -0.3, 0.1, 0.0, 0.0, 0.02])
    start_pos = robot.get_end_effector_pos(q_start)
    print(f"Start pose: {np.round(q_start, 2)}")
    print(f"Start tip position: {start_pos}")

    # 搜索一个可达的目标姿态
    print("\nSearching for a reachable target pose...")
    q_end = find_reachable_target(robot)
    if q_end is None:
        print("Failed to find reachable target! Using default.")
        q_end = np.array([0.1, 0.5, -0.8, 0.4, 0.1, 0.1, 0.02])

    end_pos = robot.get_end_effector_pos(q_end)
    print(f"Target pose: {np.round(q_end, 2)}")
    print(f"Target tip position: {end_pos}")
    print(f"Movement distance: {np.linalg.norm(end_pos - start_pos)*1000:.1f} mm")
    print()

    # 生成轨迹
    print("Generating joint-space trajectory...")
    trajectory = generate_trajectory(q_start, q_end, n_steps=60)

    # 记录所有中间状态
    tip_positions = []
    joint_positions_all = []
    for q in trajectory:
        tip_positions.append(robot.get_end_effector_pos(q))
        joint_positions_all.append(robot.get_joint_positions(q))
    tip_positions = np.array(tip_positions)

    print(f"Trajectory steps: {len(trajectory)}")
    print()

    return {
        "robot": robot,
        "trajectory": trajectory,
        "tip_positions": tip_positions,
        "joint_positions_all": joint_positions_all,
        "q_start": q_start,
        "q_end": q_end,
        "start_pos": start_pos,
        "end_pos": end_pos,
    }


def plot_results(data: dict):
    if not HAS_MPL:
        print("\n[matplotlib not available]")
        return

    robot = data["robot"]
    trajectory = data["trajectory"]
    tip_positions = data["tip_positions"]
    joint_positions_all = data["joint_positions_all"]
    start_pos = data["start_pos"]
    end_pos = data["end_pos"]

    fig = plt.figure(figsize=(16, 5))

    # ===== 左图：3D轨迹动画帧 =====
    ax3d = fig.add_subplot(131, projection='3d')

    # 绘制指尖轨迹
    ax3d.plot(tip_positions[:, 0], tip_positions[:, 1], tip_positions[:, 2],
              'g-', linewidth=2.5, alpha=0.7, label='Tip trajectory')
    ax3d.scatter(*start_pos, color='blue', s=150, marker='^', edgecolors='k', label='Start', depthshade=False)
    ax3d.scatter(*end_pos, color='lime', s=200, marker='v', edgecolors='k', label='End', depthshade=False)

    # 绘制几个关键帧的机械臂姿态
    key_indices = [0, len(trajectory)//3, 2*len(trajectory)//3, len(trajectory)-1]
    colors_frames = ['blue', 'cyan', 'orange', 'red']
    for idx, color in zip(key_indices, colors_frames):
        jpos = joint_positions_all[idx]
        xs = [p[0] for p in jpos]
        ys = [p[1] for p in jpos]
        zs = [p[2] for p in jpos]
        ax3d.plot(xs, ys, zs, '-o', color=color, linewidth=2, markersize=4, alpha=0.5)

    # 绘制最终姿态（粗线）
    jpos_final = joint_positions_all[-1]
    xs = [p[0] for p in jpos_final]
    ys = [p[1] for p in jpos_final]
    zs = [p[2] for p in jpos_final]
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(xs)))
    for i in range(len(xs) - 1):
        ax3d.plot([xs[i], xs[i+1]], [ys[i], ys[i+1]], [zs[i], zs[i+1]],
                  'k-', linewidth=4, alpha=0.9)
        ax3d.scatter(xs[i], ys[i], zs[i], color=colors[i], s=60, edgecolors='k')
    ax3d.scatter(xs[-1], ys[-1], zs[-1], color=colors[-1], s=80, edgecolors='k')

    # 画一个"虚拟示波器"位置标记
    ax3d.scatter(*end_pos, color='red', s=300, marker='*', label='Knob (target)', depthshade=False)

    ax3d.set_xlabel('X (m)')
    ax3d.set_ylabel('Y (m)')
    ax3d.set_zlabel('Z (m)')
    ax3d.set_title('3D Arm Motion Trajectory')
    ax3d.legend(loc='upper left')

    max_range = 0.35
    mid_x = (tip_positions[:, 0].max() + tip_positions[:, 0].min()) * 0.5
    mid_y = (tip_positions[:, 1].max() + tip_positions[:, 1].min()) * 0.5
    mid_z = (tip_positions[:, 2].max() + tip_positions[:, 2].min()) * 0.5
    ax3d.set_xlim(mid_x - max_range, mid_x + max_range)
    ax3d.set_ylim(mid_y - max_range, mid_y + max_range)
    ax3d.set_zlim(max(0, mid_z - max_range), mid_z + max_range)

    # ===== 中图：关节角变化曲线 =====
    axjoints = fig.add_subplot(132)
    traj = data["trajectory"]
    for i in range(6):
        axjoints.plot(traj[:, i], linewidth=2, label=robot.JOINT_NAMES[i])
    axjoints.set_xlabel('Step')
    axjoints.set_ylabel('Joint Angle (rad)')
    axjoints.set_title('Joint Space Trajectory')
    axjoints.legend(fontsize=8)
    axjoints.grid(True, alpha=0.3)

    # ===== 右图：末端位置各分量变化 =====
    axyz = fig.add_subplot(133)
    axyz.plot(tip_positions[:, 0], 'r-', linewidth=2, label='X')
    axyz.plot(tip_positions[:, 1], 'g-', linewidth=2, label='Y')
    axyz.plot(tip_positions[:, 2], 'b-', linewidth=2, label='Z')
    axyz.axhline(y=end_pos[0], color='r', linestyle='--', alpha=0.3)
    axyz.axhline(y=end_pos[1], color='g', linestyle='--', alpha=0.3)
    axyz.axhline(y=end_pos[2], color='b', linestyle='--', alpha=0.3)
    axyz.set_xlabel('Step')
    axyz.set_ylabel('Position (m)')
    axyz.set_title('End-Effector Position')
    axyz.legend()
    axyz.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = '/home/lenovo/lerobot_alohamini_lite/examples/cerebellum/demo_result.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n📊 Plot saved to: {save_path}")

    # 同时保存一张大图用于展示
    fig2, ax = plt.subplots(1, 1, figsize=(10, 8), subplot_kw={'projection': '3d'})
    ax.plot(tip_positions[:, 0], tip_positions[:, 1], tip_positions[:, 2],
            'g-', linewidth=3, alpha=0.8, label='Tip trajectory')
    ax.scatter(*start_pos, color='blue', s=200, marker='^', edgecolors='k', label='Start')
    ax.scatter(*end_pos, color='lime', s=250, marker='v', edgecolors='k', label='End')

    # 最终姿态粗线
    jpos_final = joint_positions_all[-1]
    xs = [p[0] for p in jpos_final]
    ys = [p[1] for p in jpos_final]
    zs = [p[2] for p in jpos_final]
    ax.plot(xs, ys, zs, 'k-o', linewidth=5, markersize=8, label='Final arm pose')
    ax.scatter(*end_pos, color='red', s=400, marker='*', label='Target (knob)', depthshade=False)

    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_zlabel('Z (m)', fontsize=12)
    ax.set_title('AlohaMini Cerebellum Demo\nArm Motion to Target', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(max(0, mid_z - max_range), mid_z + max_range)

    save_path2 = '/home/lenovo/lerobot_alohamini_lite/examples/cerebellum/demo_result_main.png'
    plt.savefig(save_path2, dpi=150, bbox_inches='tight')
    print(f"📊 Main plot saved to: {save_path2}")


def main():
    data = run_demo()
    plot_results(data)
    print()
    print("=" * 60)
    print("Demo complete!")
    print("=" * 60)
    print(f"The arm moved from {data['start_pos']} to {data['end_pos']}")
    print(f"Total distance: {np.linalg.norm(data['end_pos'] - data['start_pos'])*1000:.1f} mm")
    print()
    print("Files generated:")
    print("  - examples/cerebellum/demo_result.png")
    print("  - examples/cerebellum/demo_result_main.png")


if __name__ == "__main__":
    robot = AlohaMiniRobotModel()
    main()
