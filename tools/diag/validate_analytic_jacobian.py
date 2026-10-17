#!/usr/bin/env python3
"""纯数学验证：中位结构、末端雅可比、相机雅可比和误差反对称性。"""

import importlib.util
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


if (HERE / "robot_model.py").exists():
    robot_module = _load("robot_model_under_test", HERE / "robot_model.py")
else:
    from lerobot.cerebellum import robot_model as robot_module

handeye_module = _load("handeye_under_test", HERE / "set_manual_handeye.py")
ibvs_module = _load("analytic_ibvs_under_test", HERE / "test_analytic_ibvs.py")
AlohaMiniRobotModel = robot_module.AlohaMiniRobotModel


def skew(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def adjoint_vw(T):
    """[v,w] 排列下，从 source 原点到 destination 原点的 Ad(T)。"""
    R = T[:3, :3]
    p = T[:3, 3]
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[:3, 3:] = skew(p) @ R
    Ad[3:, 3:] = R
    return Ad


def interaction_matrix(uv, depth, K):
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x = (uv[0] - cx) / fx
    y = (uv[1] - cy) / fy
    L = np.array([
        [-1.0 / depth, 0.0, x / depth, x * y, -(1.0 + x * x), y],
        [0.0, -1.0 / depth, y / depth, 1.0 + y * y, -x * y, -x],
    ])
    return np.diag([fx, fy]) @ L


def analytic_image_jacobian(robot, q_rad, uv, depth, K, T_ee2cam):
    T_base2ee = robot.forward_kinematics(q_rad)
    J_base = robot.geometric_jacobian(q_rad)
    R_ee2base = T_base2ee[:3, :3].T
    rotate = np.zeros((6, 6))
    rotate[:3, :3] = R_ee2base
    rotate[3:, 3:] = R_ee2base
    J_ee = rotate @ J_base
    return interaction_matrix(uv, depth, K) @ adjoint_vw(T_ee2cam) @ J_ee


def project(T_base2cam, point_base, K):
    p_cam = np.linalg.inv(T_base2cam) @ point_base
    x, y, z = p_cam[:3]
    return np.array([K[0, 0] * x / z + K[0, 2], K[1, 1] * y / z + K[1, 2]])


def solve_dls(J, error, damping=0.3):
    return J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(2), error)


def main():
    robot = AlohaMiniRobotModel()
    T_cam2ee, T_ee2cam = handeye_module.build_handeye_transform()

    geometry = robot.midpoint_geometry()
    assert np.allclose(geometry["joint2"] - geometry["joint1"], [0.035, 0.0, 0.075])
    assert np.allclose(geometry["joint3"] - geometry["joint2"], [0.030, 0.0, 0.110])
    assert np.isclose(robot.J2_TO_J3_CENTERLINE_LENGTH, np.hypot(0.110, 0.030))
    assert np.isclose(np.degrees(robot.J2_TO_J3_CENTERLINE_OFFSET_RAD), 15.2551187)
    assert np.allclose(geometry["joint4"] - geometry["joint3"], [0.135, 0.0, 0.0])
    assert np.allclose(geometry["joint7"] - geometry["joint4"], [0.030, 0.0, 0.0])
    assert np.allclose(geometry["joint5"] - geometry["joint7"], [0.055, 0.0, 0.0])
    assert np.allclose(geometry["claw_tip"] - geometry["joint5"], [0.110, 0.0, 0.0])
    assert np.allclose(geometry["claw_forward"], [1.0, 0.0, 0.0])
    assert np.allclose(geometry["claw_plane_normal"], [0.0, 0.0, 1.0])
    intersection_cam = T_ee2cam @ np.array([0.040, 0.0, 0.0, 1.0])
    assert np.allclose(intersection_cam[:3], [0.0, 0.0, 0.175], atol=1e-10)
    derived_tilt = np.arcsin(0.065 / 0.175)
    expected_camera_center_ee = np.array([
        0.040 - 0.175 * np.cos(derived_tilt),
        0.0,
        0.065,
    ])
    assert np.allclose(T_cam2ee[:3, 3], expected_camera_center_ee, atol=1e-10)
    assert np.isclose(np.sin(derived_tilt), 0.065 / 0.175, atol=1e-12)
    assert not np.allclose(T_ee2cam[:2, 3], [0.0, 0.0])

    # 串联变换不能把后级关节当成固定世界轴：前级转动必须同时改变
    # 后级关节的基座坐标和基座坐标系中的转轴方向。
    q_zero = np.zeros(robot.num_joints)
    _, origins_zero, axes_zero, _ = robot._kinematic_state(q_zero)
    assert np.allclose(axes_zero[4], [-1.0, 0.0, 0.0])  # ID5实机验证后的正轴

    q_j1_right = q_zero.copy()
    q_j1_right[0] = np.pi / 2
    _, origins_j1, axes_j1, _ = robot._kinematic_state(q_j1_right)
    assert np.allclose(origins_zero[1], [0.035, 0.0, 0.075])
    assert np.allclose(axes_zero[1], [0.0, 1.0, 0.0])
    assert np.allclose(origins_j1[1], [0.0, -0.035, 0.075], atol=1e-12)
    assert np.allclose(axes_j1[1], [1.0, 0.0, 0.0], atol=1e-12)

    q_palm_vertical = q_zero.copy()
    q_palm_vertical[3] = np.pi / 2  # ID4把手掌从水平面转到竖直面
    _, origins_vertical, axes_vertical, _ = robot._kinematic_state(q_palm_vertical)
    assert np.allclose(origins_zero[5], [0.230, 0.0, 0.185])  # ID7
    assert np.allclose(axes_zero[5], [0.0, 0.0, -1.0])
    assert np.allclose(origins_vertical[5], [0.200, 0.0, 0.155], atol=1e-12)
    assert np.allclose(axes_vertical[5], [-1.0, 0.0, 0.0], atol=1e-12)

    q_deg = np.array([12.0, 25.0, -18.0, 15.0, 8.0, -10.0, 0.0])
    q_rad = np.radians(q_deg)
    eps = 1e-6

    # 机器人末端几何雅可比有限差分。
    J_robot = robot.geometric_jacobian(q_rad)
    J_robot_num = np.zeros_like(J_robot)
    T0 = robot.forward_kinematics(q_rad)
    for i in range(6):
        qp = q_rad.copy()
        qm = q_rad.copy()
        qp[i] += eps
        qm[i] -= eps
        Tp = robot.forward_kinematics(qp)
        Tm = robot.forward_kinematics(qm)
        J_robot_num[:3, i] = (Tp[:3, 3] - Tm[:3, 3]) / (2.0 * eps)
        Rdot = (Tp[:3, :3] - Tm[:3, :3]) / (2.0 * eps)
        omega_hat = Rdot @ T0[:3, :3].T
        J_robot_num[3:, i] = [omega_hat[2, 1], omega_hat[0, 2], omega_hat[1, 0]]

    robot_error = float(np.max(np.abs(J_robot - J_robot_num)))
    assert robot_error < 1e-7, robot_error
    assert np.allclose(J_robot[:, 6], 0.0)

    # 固定空间点的图像雅可比有限差分。
    K = np.array([[500.0, 0.0, 320.0], [0.0, 510.0, 240.0], [0.0, 0.0, 1.0]])
    depth = 0.30
    T_base2cam = T0 @ T_cam2ee
    point_cam = np.array([0.025, -0.018, depth, 1.0])
    point_base = T_base2cam @ point_cam
    uv0 = project(T_base2cam, point_base, K)
    J_image = analytic_image_jacobian(robot, q_rad, uv0, depth, K, T_ee2cam)
    controller = ibvs_module.AnalyticIBVS(
        None, None, robot, K, T_ee2cam, depth_estimate=depth
    )
    J_controller = controller.compute_image_jacobian(q_deg, uv0)
    assert np.allclose(J_controller, J_image, atol=1e-10)

    # 在线深度估计：使用明显偏离光轴的目标，验证 dp=a/Z+b 的分解和反解。
    uv_off_axis = np.array([472.0, 108.0])
    true_depth = 0.34
    dq_depth_deg = np.array([0.55, -0.75, 0.65, -0.45, 0.0, 0.35, 0.0])
    dq_depth_rad = np.radians(dq_depth_deg)
    depth_controller = ibvs_module.AnalyticIBVS(
        None, None, robot, K, T_ee2cam, depth_estimate=0.20
    )
    Jt, Jr = depth_controller.image_jacobian_components(q_deg, uv_off_axis)
    observed_depth_motion = (Jt / true_depth + Jr) @ dq_depth_rad
    depth_result = depth_controller.update_depth_from_motion(
        q_deg - 0.5 * dq_depth_deg,
        uv_off_axis - 0.5 * observed_depth_motion,
        q_deg + 0.5 * dq_depth_deg,
        uv_off_axis + 0.5 * observed_depth_motion,
    )
    assert depth_result["accepted"], depth_result
    assert np.isclose(depth_result["raw_depth"], true_depth, atol=2e-3), depth_result
    assert depth_result["residual_px"] < 0.1, depth_result
    assert 0.20 < depth_result["new_depth"] < true_depth
    J_image_num = np.zeros_like(J_image)
    for i in range(6):
        qp = q_rad.copy()
        qm = q_rad.copy()
        qp[i] += eps
        qm[i] -= eps
        uvp = project(robot.forward_kinematics(qp) @ T_cam2ee, point_base, K)
        uvm = project(robot.forward_kinematics(qm) @ T_cam2ee, point_base, K)
        J_image_num[:, i] = (uvp - uvm) / (2.0 * eps)

    image_error = float(np.max(np.abs(J_image - J_image_num)))
    assert image_error < 1e-5, image_error
    assert np.allclose(J_image[:, 6], 0.0)

    # 用户提出的关键逻辑：同一姿态下，反向像素误差必须产生严格反向命令。
    quadrant_errors = (
        np.array([100.0, 80.0]),
        np.array([100.0, -80.0]),
        np.array([-100.0, 80.0]),
        np.array([-100.0, -80.0]),
    )
    commands = [controller.solve_joint_delta(J_controller, e) for e in quadrant_errors]
    assert all(np.isclose(command[4], 0.0) for command in commands)  # ID5 locked
    assert all(np.isclose(command[6], 0.0) for command in commands)  # ID6 gripper
    odd_error = max(
        np.max(np.abs(commands[0] + commands[3])),
        np.max(np.abs(commands[1] + commands[2])),
    )
    assert odd_error < 1e-10, odd_error

    print("中位结构: PASS")
    print(f"  shoulder={geometry['shoulder']}")
    print(f"  elbow={geometry['elbow']} (角度按110mm大臂主体；J3固定下偏30mm)")
    print(f"  wrist={geometry['wrist']} (小臂水平向前)")
    print(f"  claw_tip={geometry['claw_tip']}, plane_normal={geometry['claw_plane_normal']}")
    print("夹爪列: PASS (J[:,6] == 0)")
    print("串联坐标传播: PASS (J1改变J2坐标/轴；ID4改变ID7坐标/轴)")
    print(f"末端雅可比有限差分: PASS, max_error={robot_error:.3e}")
    print(f"相机雅可比有限差分: PASS, max_error={image_error:.3e}")
    print(
        "离轴目标在线估深: PASS, "
        f"true={true_depth:.3f}m, raw={depth_result['raw_depth']:.3f}m, "
        f"updated={depth_result['new_depth']:.3f}m"
    )
    print(f"相反像素误差→相反关节命令: PASS, max_error={odd_error:.3e}")
    for error, command in zip(quadrant_errors, commands):
        print(f"  error={error.astype(int)} -> dq(active)={np.round(command[:6], 5)}")


if __name__ == "__main__":
    main()
