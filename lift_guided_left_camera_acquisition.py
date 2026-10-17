#!/usr/bin/env python3
"""Use the lift camera to bring a target into the left wrist-camera view.

This is the bridge between global (lift) vision and the existing eye-in-hand
IBVS loop.  It deliberately stops after the wrist camera confirms that the
target is visible; the caller can then start ``test_analytic_ibvs.py``.

The lift-camera workspace calibration maps tabletop pixels into the *same
robot-base frame* used by ``AlohaMiniRobotModel``.  A homography is valid only
for targets resting on that calibrated tabletop.  The default mode is planning
only.  ``--execute`` additionally requires a typed confirmation before it
enables torque or sends a joint goal.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from lift_target_observer import _normalize_detection, _project_to_table, _vision_request
from test_analytic_ibvs import CAMERA_DEVICE, CAMERA_HEIGHT, CAMERA_WIDTH, JOINT_NAMES, LEFT_ARM_PORT, LeftArmInterface
from vision_scene_analyzer import capture_jpeg

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_WORKSPACE = Path.home() / ".config/alohamini/lift_workspace.json"
DEFAULT_HANDEYE = Path.home() / ".cache/lerobot/hand_eye_calibration.npz"
DEFAULT_SAFE_ENVELOPE = PROJECT_DIR / "left_arm_safe_limits.json"

MIN_LIFT_CONFIDENCE = 0.70
MAX_HOMOGRAPHY_ERROR_MM = 10.0
MAX_JOINT_STEP_DEG = 2.0
MIN_CAMERA_STANDOFF_M = 0.18
MAX_CAMERA_STANDOFF_M = 0.42


def _unit(value: np.ndarray, name: str) -> np.ndarray:
    norm = float(np.linalg.norm(value))
    if norm < 1e-9:
        raise ValueError(f"{name} 长度为零，无法构造观察朝向")
    return value / norm


def _look_at(camera_position: np.ndarray, target_position: np.ndarray) -> np.ndarray:
    """Return ^base_R_cam, whose camera +Z axis points to ``target_position``."""
    z_axis = _unit(target_position - camera_position, "相机到目标向量")
    # Keep image vertical approximately aligned with robot-base +Z.  Switch the
    # reference if the optical axis is nearly vertical.
    reference_up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(z_axis, reference_up))) > 0.95:
        reference_up = np.array([1.0, 0.0, 0.0])
    x_axis = _unit(np.cross(z_axis, reference_up), "相机横向轴")
    y_axis = _unit(np.cross(z_axis, x_axis), "相机纵向轴")
    return np.column_stack((x_axis, y_axis, z_axis))


def _camera_pose_from_joints(robot, q_rad: np.ndarray, T_cam2ee: np.ndarray) -> np.ndarray:
    """由左臂 FK 和手眼外参得到 wrist-camera 在 ID1/base 中的位姿。"""
    # T_cam2ee is named by source/target: it is ^ee T_cam.
    return robot.forward_kinematics(q_rad) @ T_cam2ee


def _view_constrained_ik(
    robot,
    T_cam2ee: np.ndarray,
    target_m: np.ndarray,
    desired_camera_m: np.ndarray,
    seeds: list[np.ndarray],
    joint_reference: np.ndarray | None = None,
    joint_weights: np.ndarray | None = None,
    joint_bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, bool, dict[str, float]]:
    """求解相机位置和光轴指向，不强行约束绕光轴的滚转角。"""
    best_q = None
    best = {"cost": float("inf"), "position_error_m": float("inf"), "aim_error_deg": float("inf"), "iterations": 0}
    limits = robot.JOINT_LIMITS
    lower = limits[:, 0].copy() if joint_bounds is None else np.asarray(joint_bounds[0], dtype=float)
    upper = limits[:, 1].copy() if joint_bounds is None else np.asarray(joint_bounds[1], dtype=float)
    reference = None if joint_reference is None else np.asarray(joint_reference, dtype=float)
    weights = np.zeros(6) if joint_weights is None else np.asarray(joint_weights, dtype=float)[:6]
    aim_weight_m = 0.08  # 10°指向误差约等效于 14 mm 位置误差

    def residual(q):
        T = _camera_pose_from_joints(robot, q, T_cam2ee)
        position_error = desired_camera_m - T[:3, 3]
        forward = _unit(T[:3, 2], "腕相机光轴")
        wanted = _unit(target_m - T[:3, 3], "相机到目标向量")
        # Use vector difference, not cross-product: anti-parallel axes must be a large error.
        view_error = np.concatenate((position_error, aim_weight_m * (wanted - forward)))
        if reference is None:
            return view_error
        # Secondary posture preference.  It selects among view-valid poses but
        # does not change the success criterion for camera position/aim.
        return np.concatenate((view_error, weights * (q[:6] - reference[:6])))

    for seed in seeds:
        q = np.asarray(seed, dtype=float).copy()
        q = np.clip(q, lower, upper)
        q[6] = float(np.clip(q[6], lower[6], upper[6]))
        for iteration in range(420):
            r = residual(q)
            T = _camera_pose_from_joints(robot, q, T_cam2ee)
            position_error = float(np.linalg.norm(desired_camera_m - T[:3, 3]))
            forward = _unit(T[:3, 2], "腕相机光轴")
            wanted = _unit(target_m - T[:3, 3], "相机到目标向量")
            aim_error = float(np.degrees(np.arccos(np.clip(np.dot(forward, wanted), -1.0, 1.0))))
            cost = float(np.linalg.norm(r))
            if cost < best["cost"]:
                best_q = q.copy()
                best = {"cost": cost, "position_error_m": position_error, "aim_error_deg": aim_error, "iterations": iteration}
            if position_error <= 0.006 and aim_error <= 12.0:
                return q, True, best
            jacobian = np.zeros((len(r), 6))
            epsilon = 1e-4
            for column in range(6):
                qp = q.copy(); qp[column] += epsilon
                qm = q.copy(); qm[column] -= epsilon
                jacobian[:, column] = (residual(qp) - residual(qm)) / (2.0 * epsilon)
            # residual(q + dq) ~= residual + J*dq; DLS step toward zero residual.
            damping = 0.012
            dq = -jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + damping * np.eye(len(r)), r
            )
            q[:6] = np.clip(q[:6] + 0.35 * dq, lower[:6], upper[:6])
    return best_q, False, best


def _load_workspace(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise RuntimeError(
            f"缺少升降台工作区标定：{path}。先用 calibrate_lift_workspace.py "
            "将升降台像素点标定到 AlohaMiniRobotModel 的 base 坐标（单位 mm）。"
        )
    config = json.loads(path.read_text(encoding="utf-8"))
    matrix = np.asarray(config.get("homography_image_to_base_mm"), dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise RuntimeError("工作区标定缺少有效 homography_image_to_base_mm")
    error = config.get("reprojection_error_mm", {})
    max_error = float(error.get("max", float("inf"))) if isinstance(error, dict) else float("inf")
    if max_error > MAX_HOMOGRAPHY_ERROR_MM:
        raise RuntimeError(
            f"升降台工作区标定最大重投影误差 {max_error:.1f} mm，超过 "
            f"{MAX_HOMOGRAPHY_ERROR_MM:.1f} mm；拒绝据此移动机械臂。"
        )
    return config


def _load_safe_envelope(path: Path) -> dict[str, tuple[float, float]]:
    if not path.exists():
        raise RuntimeError(
            f"缺少人工教学安全包络：{path}。先运行 teach_left_arm_safe_limits.py，"
            "再允许自动移动。"
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    limits = raw.get("taught_joint_envelope_deg")
    if not isinstance(limits, dict):
        raise RuntimeError("安全包络文件缺少 taught_joint_envelope_deg")
    result: dict[str, tuple[float, float]] = {}
    for name in JOINT_NAMES:
        item = limits.get(name)
        if not isinstance(item, dict):
            raise RuntimeError(f"安全包络缺少 {name}")
        result[name] = (float(item["min_deg"]), float(item["max_deg"]))
    return result


def _within_envelope(q_deg: np.ndarray, envelope: dict[str, tuple[float, float]]) -> tuple[bool, list[str]]:
    errors = []
    for name, value in zip(JOINT_NAMES, q_deg):
        lo, hi = envelope[name]
        if not lo <= float(value) <= hi:
            errors.append(f"{name}={value:.1f}° 不在人工安全范围 [{lo:.1f}, {hi:.1f}]°")
    return not errors, errors


def _plan_joint_goal(
    target_base_m: np.ndarray,
    current_q_deg: np.ndarray,
    handeye_path: Path,
    standoff_m: float,
    height_offset_m: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not handeye_path.exists():
        raise RuntimeError(f"缺少左臂手眼外参：{handeye_path}")
    if not MIN_CAMERA_STANDOFF_M <= standoff_m <= MAX_CAMERA_STANDOFF_M:
        raise ValueError(f"--standoff-m 必须在 {MIN_CAMERA_STANDOFF_M} 到 {MAX_CAMERA_STANDOFF_M} m")

    from lerobot.cerebellum.ik_solver import IKSolver
    from lerobot.cerebellum.robot_model import AlohaMiniRobotModel

    handeye = np.load(handeye_path)
    T_cam2ee = np.asarray(handeye["T_cam2ee"], dtype=float)
    if T_cam2ee.shape != (4, 4):
        raise RuntimeError("手眼标定 T_cam2ee 不是 4x4 矩阵")

    # Keep the observation camera above the target and at a moderate radial
    # distance from the robot base.  The desired optical axis then looks at the
    # tabletop target.  This creates a full end-effector pose for IK.
    radial = target_base_m[:2].copy()
    radial_norm = float(np.linalg.norm(radial))
    if radial_norm < 0.05:
        radial = np.array([1.0, 0.0])
    else:
        radial /= radial_norm
    camera_pos = np.array([
        target_base_m[0] - radial[0] * standoff_m,
        target_base_m[1] - radial[1] * standoff_m,
        target_base_m[2] + height_offset_m,
    ])
    R_base_cam = _look_at(camera_pos, target_base_m)
    T_base_cam = np.eye(4)
    T_base_cam[:3, :3] = R_base_cam
    T_base_cam[:3, 3] = camera_pos

    # ^base_T_ee = ^base_T_cam @ ^cam_T_ee.
    T_base_ee = T_base_cam @ np.linalg.inv(T_cam2ee)
    robot = AlohaMiniRobotModel()
    solver = IKSolver(robot, max_iters=350, pos_tolerance=0.004, ori_tolerance=0.12, damping=0.06, step_size=0.35)
    initial_rad = np.radians(np.asarray(current_q_deg, dtype=float))
    # 观察任务只需要相机中心和光轴；不对绕光轴的滚转角施加无关约束。
    position_q, position_success, position_info = solver.solve(
        T_base_ee[:3, 3], initial_guess=initial_rad,
        position_only=True, use_multiple_seeds=True,
    )
    if not position_success:
        raise RuntimeError(
            f"Observation-position IK did not converge; error={position_info.get('final_error', float('nan')):.4f}m"
        )
    q_rad, success, aim_info = _view_constrained_ik(
        robot, T_cam2ee, target_base_m, camera_pos,
        [position_q, initial_rad, np.zeros(7)],
    )
    if not success:
        raise RuntimeError(
            "无法同时满足左腕相机观察位置和朝向目标的约束；拒绝执行位置-only观察姿态。"
        )
    orientation_relaxed = False
    view_constrained = True
    info = {"final_error": aim_info["position_error_m"], "iterations": aim_info["iterations"]}


    q_deg = np.degrees(q_rad)
    # Preserve the currently open gripper.  It does not affect camera pose.
    q_deg[6] = float(current_q_deg[6])
    return q_deg, {
        "target_base_m": target_base_m.tolist(),
        "desired_camera_position_m": camera_pos.tolist(),
        "desired_ee_position_m": T_base_ee[:3, 3].tolist(),
        "ik_final_error_m": float(info.get("final_error", 0.0)),
        "ik_iterations": int(info.get("iterations", 0)),
        "orientation_relaxed": orientation_relaxed,
        "view_constrained": view_constrained,
        "camera_aim_error_deg": None if aim_info is None else float(aim_info["aim_error_deg"]),
    }


def _safe_move(arm: LeftArmInterface, start_deg: np.ndarray, goal_deg: np.ndarray, envelope: dict[str, tuple[float, float]]) -> None:
    delta = goal_deg - start_deg
    steps = max(1, int(np.ceil(np.max(np.abs(delta)) / MAX_JOINT_STEP_DEG)))
    for index in range(1, steps + 1):
        desired = start_deg + delta * (index / steps)
        safe, reasons = _within_envelope(desired, envelope)
        if not safe:
            raise RuntimeError("插值路径离开安全包络：" + "；".join(reasons))
        present = arm.get_joint_positions().astype(float)
        command = desired.copy()
        id3_desired = float(desired[2] - present[2])
        if abs(id3_desired) >= 0.15:
            from visual_approach import id3_goal_delta

            lo3, hi3 = arm.joint_limits[2]
            command[2] = float(
                np.clip(float(present[2]) + id3_goal_delta(present, id3_desired), lo3, hi3)
            )
        arm.set_joint_positions(command)
        measured, _ = arm.wait_for_command_response(start_deg, desired, timeout=2.0)
        if np.max(np.abs(measured[:6] - desired[:6])) > 8.0:
            raise RuntimeError("舵机未按计划跟踪观察位，已停止后续动作")
        time.sleep(0.15)


def main() -> int:
    parser = argparse.ArgumentParser(description="升降台视觉引导左臂相机获取目标")
    parser.add_argument("target", help="目标文字描述")
    parser.add_argument("--lift-device", default="/dev/video2")
    parser.add_argument("--left-device", default=CAMERA_DEVICE)
    parser.add_argument("--width", type=int, default=CAMERA_WIDTH)
    parser.add_argument("--height", type=int, default=CAMERA_HEIGHT)
    parser.add_argument("--workspace-config", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--handeye", type=Path, default=DEFAULT_HANDEYE)
    parser.add_argument("--safe-envelope", type=Path, default=DEFAULT_SAFE_ENVELOPE)
    parser.add_argument("--standoff-m", type=float, default=0.25)
    parser.add_argument("--height-offset-m", type=float, default=0.12)
    parser.add_argument("--plan-output", type=Path, default=Path("/tmp/alohamini_lift_guided_plan.json"))
    parser.add_argument("--execute", action="store_true", help="实际移动左臂；默认仅生成计划")
    args = parser.parse_args()

    try:
        workspace = _load_workspace(args.workspace_config)
        lift_jpeg = capture_jpeg(args.lift_device, args.width, args.height)
        detection = _normalize_detection(_vision_request(lift_jpeg, args.target), args.width, args.height)
        if not detection["found"] or detection["confidence"] < MIN_LIFT_CONFIDENCE:
            raise RuntimeError(f"升降台相机未可靠识别目标：{detection.get('reason', '')}")
        projected = _project_to_table(detection["pixel_center"], args.workspace_config)
        if projected is None:
            raise RuntimeError("无法把升降台检测投影到机器人基座坐标")
        xy_mm = np.asarray(projected["target_base_mm"], dtype=float)
        target_m = np.array([xy_mm[0] / 1000.0, xy_mm[1] / 1000.0, float(projected["table_z_mm"]) / 1000.0])

        if not args.execute:
            # In plan mode no serial-port access or torque changes are made.
            from lerobot.cerebellum.ik_solver import IKSolver
            from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
            _ = (IKSolver, AlohaMiniRobotModel)  # Import check for the deployment environment.
            current_deg = np.zeros(7)
            plan_q, planning = _plan_joint_goal(target_m, current_deg, args.handeye, args.standoff_m, args.height_offset_m)
            payload = {"mode": "dry-run", "detection": detection, "workspace": workspace, "planned_joint_deg_from_zero_seed": plan_q.tolist(), **planning}
            args.plan_output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            print("dry-run：未访问舵机、未发送动作。", file=sys.stderr)
            return 0

        envelope = _load_safe_envelope(args.safe_envelope)
        print("即将基于升降台定位移动左臂至观察位。请确认人体、右臂、桌面和线缆均已避让。")
        if input("输入 LIFT_GUIDED_MOVE 继续，其他输入取消：").strip() != "LIFT_GUIDED_MOVE":
            print("已取消，未连接机械臂。")
            return 0
        arm = LeftArmInterface(port=LEFT_ARM_PORT)
        try:
            arm.connect()
            current = arm.get_joint_positions().astype(float)
            safe, reasons = _within_envelope(current, envelope)
            if not safe:
                raise RuntimeError("当前姿态不在人工安全包络：" + "；".join(reasons))
            goal, planning = _plan_joint_goal(target_m, current, args.handeye, args.standoff_m, args.height_offset_m)
            safe, reasons = _within_envelope(goal, envelope)
            if not safe:
                raise RuntimeError("规划观察位不在人工安全包络：" + "；".join(reasons))
            payload = {"mode": "execute", "detection": detection, "planned_joint_deg": goal.tolist(), **planning}
            args.plan_output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            arm.lock_current_pose(current)
            _safe_move(arm, current, goal, envelope)
        finally:
            try:
                arm.disconnect()
            except Exception:
                pass

        # Torque is now released.  Capture only to verify the target has entered
        # the wrist camera image; it does not start IBVS automatically.
        left_jpeg = capture_jpeg(args.left_device, args.width, args.height)
        left_detection = _normalize_detection(_vision_request(left_jpeg, args.target), args.width, args.height)
        print(json.dumps({"left_camera_detection_after_move": left_detection, "next_step": "目标可见后再人工启动现有 IBVS"}, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
