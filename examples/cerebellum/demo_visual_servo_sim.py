#!/usr/bin/env python3
"""
PyBullet仿真演示：机械臂指向示波器旋钮

效果：
- 打开3D可视化窗口
- 场景中有一个简化示波器模型，红色旋钮为目标
- 机械臂从初始姿态开始，通过视觉伺服逐步将指尖移向旋钮
- 实时显示像素误差收敛曲线

运行方式:
    cd ~/lerobot_alohamini_lite
    source ~/miniconda/etc/profile.d/conda.sh
    conda activate lerobot_alohamini_lite
    pip install pybullet  # 如果还没装
    python examples/cerebellum/demo_visual_servo_sim.py
"""

import time

import numpy as np

from lerobot.cerebellum import (
    AlohaMiniRobotModel,
    HandEyeCalibration,
    IKSolver,
    IBVSController,
    PinholeCamera,
    SimRobotInterface,
)


def get_tip_pixel_from_sim(sim: SimRobotInterface, camera: PinholeCamera, handeye: HandEyeCalibration) -> np.ndarray:
    """通过几何计算获取仿真中指尖的像素坐标（避免真的渲染画面）"""
    # 当前末端3D位置
    pos, _ = sim.get_end_effector_pose()
    # 基座 → 像素
    uv = handeye.base_to_pixel(pos)
    return uv


def main():
    print("=" * 60)
    print("AlohaMini Cerebellum Demo: Pointing to Oscilloscope Knob")
    print("=" * 60)
    print()
    print("This demo runs entirely in PyBullet simulation.")
    print("No real hardware is needed.")
    print()

    # ===== 1. 初始化仿真环境 =====
    print("[1/5] Initializing PyBullet simulation...")
    sim = SimRobotInterface(gui=True)
    sim.connect()

    # ===== 2. 添加示波器模型 =====
    print("[2/5] Adding oscilloscope to scene...")
    # 示波器放在机械臂前方0.3m，右侧0.1m，高度0.1m
    osc_pos = np.array([0.30, 0.10, 0.10])
    _, _, _, knob_pos = sim.add_oscilloscope(osc_pos)
    print(f"    Oscilloscope at: {osc_pos}")
    print(f"    Knob (target) at: {knob_pos}")

    # ===== 3. 设置视觉伺服参数 =====
    print("[3/5] Setting up visual servo controller...")

    robot = AlohaMiniRobotModel()
    ik = IKSolver(robot)
    camera = PinholeCamera(fx=600, fy=600, cx=320, cy=240, width=640, height=480)

    # 手眼标定（仿真中直接构造，无需真的标定）
    # 假设相机在基座旁：T_cam2base = 固定变换
    handeye = HandEyeCalibration(camera)
    handeye.T_cam2base = np.array([
        [0, -1, 0, 0.0],
        [0, 0, -1, -0.3],
        [1, 0, 0, 0.4],
        [0, 0, 0, 1.0],
    ])

    # 计算目标旋钮的像素坐标
    target_uv = handeye.base_to_pixel(knob_pos)
    print(f"    Target knob pixel: ({target_uv[0]:.1f}, {target_uv[1]:.1f})")

    controller = IBVSController(
        robot_model=robot,
        ik_solver=ik,
        camera=camera,
        handeye=handeye,
        interface=sim,
        lambda_gain=0.3,
        depth_estimate=0.35,
        error_threshold=20.0,  # 像素
    )

    # ===== 4. 初始姿态设置 =====
    print("[4/5] Moving to initial pose...")
    q_init = np.array([0.0, 0.5, -1.0, 0.5, 0.0, 0.0, 0.02])
    sim.set_joint_positions(q_init, duration=1.0)
    time.sleep(0.5)

    # 记录初始指尖像素
    tip_uv_init = get_tip_pixel_from_sim(sim, camera, handeye)
    print(f"    Initial fingertip pixel: ({tip_uv_init[0]:.1f}, {tip_uv_init[1]:.1f})")
    init_error = np.linalg.norm(target_uv - tip_uv_init)
    print(f"    Initial pixel error: {init_error:.1f} px")

    # ===== 5. 运行视觉伺服闭环 =====
    print()
    print("[5/5] Running visual servo loop...")
    print("    (Close the PyBullet window to stop)")
    print()

    max_steps = 150
    error_history = []
    step_times = []

    for step in range(max_steps):
        t0 = time.time()

        # 获取当前状态
        current_joints = sim.get_joint_positions()
        current_tip_uv = get_tip_pixel_from_sim(sim, camera, handeye)

        # 计算像素误差
        error = np.linalg.norm(target_uv - current_tip_uv)
        error_history.append(error)

        # 打印进度
        if step % 10 == 0 or error < controller.error_threshold:
            print(f"  Step {step:3d}: fingertip=({current_tip_uv[0]:6.1f},{current_tip_uv[1]:6.1f}) "
                  f"target=({target_uv[0]:6.1f},{target_uv[1]:6.1f}) error={error:6.1f}px")

        # 检查收敛
        if error < controller.error_threshold:
            print()
            print("✅ Converged! Fingertip is pointing at the knob.")
            break

        # PBVS控制步
        new_q = controller.control_step_pbvs(target_uv, current_joints)

        # 发送到仿真
        sim.set_joint_positions(new_q, duration=0.05)

        step_times.append(time.time() - t0)

    else:
        print()
        print("⚠️  Max steps reached without full convergence.")

    # ===== 6. 结果报告 =====
    print()
    print("=" * 60)
    print("Demo Results")
    print("=" * 60)
    print(f"Initial error: {init_error:.1f} px")
    print(f"Final error:   {error_history[-1]:.1f} px")
    print(f"Steps taken:   {len(error_history)}")
    print(f"Avg step time: {np.mean(step_times)*1000:.1f} ms")
    print(f"Success:       {'Yes' if error_history[-1] < controller.error_threshold else 'No'}")
    print()
    print("Press Enter in this terminal to close simulation...")
    input()

    sim.disconnect()
    print("Simulation closed.")


if __name__ == "__main__":
    main()
