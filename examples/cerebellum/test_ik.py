#!/usr/bin/env python3
"""
测试逆运动学求解器

运行方式:
    cd ~/lerobot_alohamini_lite
    source ~/miniconda/etc/profile.d/conda.sh
    conda activate lerobot_alohamini_lite
    python examples/cerebellum/test_ik.py
"""

import numpy as np

from lerobot.cerebellum import AlohaMiniRobotModel, IKSolver


def test_ik_random_targets():
    """对随机目标位置测试IK求解"""
    print("=" * 60)
    print("Test 1: IK on random target positions")
    print("=" * 60)

    robot = AlohaMiniRobotModel()
    ik = IKSolver(robot)

    np.random.seed(42)
    n_tests = 20
    errors = []
    successes = []

    for i in range(n_tests):
        # 随机生成一个可达的目标位置（通过随机关节角做FK得到）
        q_random = np.random.uniform(-0.5, 0.5, size=7)
        q_random = robot.clip_to_limits(q_random)
        target_pos = robot.get_end_effector_pos(q_random)

        # 用IK求解
        q_sol, success, info = ik.solve(target_pos, position_only=True)
        final_pos = robot.get_end_effector_pos(q_sol)
        err = np.linalg.norm(target_pos - final_pos)

        errors.append(err)
        successes.append(success)

        status = "✅" if success else "⚠️"
        print(f"  Target {i+1}: {status} err={err*1000:.2f}mm, iters={info['iterations']}")

    print()
    print(f"Success rate: {sum(successes)}/{n_tests} ({100*sum(successes)/n_tests:.0f}%)")
    print(f"Mean error: {np.mean(errors)*1000:.2f} mm")
    print(f"Max error: {np.max(errors)*1000:.2f} mm")


def test_ik_convergence_path():
    """可视化单条IK收敛路径"""
    print()
    print("=" * 60)
    print("Test 2: IK convergence path for a single target")
    print("=" * 60)

    robot = AlohaMiniRobotModel()
    ik = IKSolver(robot, max_iters=100)

    # 目标：机械臂前伸0.25m，高度0.15m
    target_pos = np.array([0.25, 0.0, 0.15])

    q_sol, success, info = ik.solve(target_pos, position_only=True)
    print(f"Target: {target_pos}")
    print(f"Success: {success}")
    print(f"Final joint angles: {np.round(q_sol, 3)}")
    print(f"Iterations: {info['iterations']}")
    print(f"Final position: {robot.get_end_effector_pos(q_sol)}")
    print(f"Error history (last 10): {[f'{e*1000:.1f}' for e in info['error_history'][-10:]]} mm")


if __name__ == "__main__":
    test_ik_random_targets()
    test_ik_convergence_path()
    print()
    print("All IK tests completed!")
