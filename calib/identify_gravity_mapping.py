#!/usr/bin/env python3
"""采集舵机在重力负载下的 Goal_Position -> 实际角度映射。

一次只扫描一个关节，其他关节保持启动时的绝对Goal。程序沿两个方向逐级
扫描，以同时记录重力静差、局部响应比例和回差。采集结果用于后续拟合
“期望实际角 -> 所需Goal角”的逆映射，不能替代正式视觉闭环和安全限幅。
"""

import argparse
import csv
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from test_analytic_ibvs import (
    JOINT_NAMES,
    LEFT_ARM_PORT,
    LeftArmInterface,
)


SHORT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "wrist_yaw",
    "gripper",
]
TESTABLE_SHORT_NAMES = SHORT_NAMES[:6]


def ramp(start: float, end: float, max_step: float) -> list[float]:
    """生成包含两端且相邻差不超过max_step的线性序列。"""
    distance = abs(end - start)
    if distance < 1e-9:
        return [float(start)]
    count = max(1, int(math.ceil(distance / max_step)))
    return np.linspace(start, end, count + 1, dtype=float).tolist()


def build_schedule(center: float, lo: float, hi: float, step: float) -> list[float]:
    """中心→低端→高端→低端→中心，获得双向回差数据并安全返回。"""
    schedule = [float(center)]
    for start, end in ((center, lo), (lo, hi), (hi, lo), (lo, center)):
        schedule.extend(ramp(start, end, step)[1:])
    return schedule


def wait_until_settled(
    arm: LeftArmInterface,
    timeout: float,
    stable_delta_deg: float = 0.12,
    stable_samples: int = 6,
) -> tuple[np.ndarray, float, bool]:
    """等待全部运动关节连续若干次几乎不变；到不了Goal也可判定静态平衡。"""
    start = time.time()
    previous = arm.get_joint_positions().astype(float)
    stable = 0
    while time.time() - start < timeout:
        time.sleep(0.12)
        current = arm.get_joint_positions().astype(float)
        if np.max(np.abs(current[:6] - previous[:6])) <= stable_delta_deg:
            stable += 1
            if stable >= stable_samples:
                return current, time.time() - start, True
        else:
            stable = 0
        previous = current
    return previous, time.time() - start, False


def safe_read(bus, register: str, motor: str):
    try:
        return int(bus.read(register, motor, normalize=False))
    except Exception as exc:
        print(f"  警告：读取 {register} 失败: {exc}")
        return None


def direction_name(delta: float) -> str:
    if delta > 1e-9:
        return "increasing_goal"
    if delta < -1e-9:
        return "decreasing_goal"
    return "initial"


def parse_float_list(text: str) -> list[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("列表不能为空")
    return values


def load_pose_plan(path: Path) -> list[dict]:
    document = json.loads(path.expanduser().read_text(encoding="utf-8"))
    poses = document.get("poses", document) if isinstance(document, dict) else document
    if not isinstance(poses, list) or not poses:
        raise ValueError("姿态计划必须包含非空 poses 列表")
    normalized = []
    for index, pose in enumerate(poses, 1):
        try:
            normalized.append({
                "id2_deg": float(pose["id2_deg"]),
                "id3_deg": float(pose["id3_deg"]),
                "id4_deg": float(pose["id4_deg"]),
            })
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"姿态计划第{index}项缺少 id2_deg/id3_deg/id4_deg") from exc
    return normalized


def move_selected_goal(
    arm: LeftArmInterface,
    goal_vector: np.ndarray,
    joint_index: int,
    target_goal: float,
    max_step: float,
    settle_timeout: float,
) -> tuple[np.ndarray, np.ndarray]:
    """只移动被测关节Goal，并以小步安全接近指定基准。"""
    current_goal = np.asarray(goal_vector, dtype=float).copy()
    actual = arm.get_joint_positions().astype(float)
    for value in ramp(float(current_goal[joint_index]), target_goal, max_step)[1:]:
        command = current_goal.copy()
        command[joint_index] = value
        arm.set_joint_positions(command)
        actual, _, _ = wait_until_settled(arm, settle_timeout)
        current_goal = arm.get_joint_goals().astype(float)
    return current_goal, actual



def move_axis_to_measured_angle(
    arm: LeftArmInterface,
    goal_vector: np.ndarray,
    joint_index: int,
    target_actual_deg: float,
    max_goal_step_deg: float,
    settle_timeout: float,
    tolerance_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """用受限 Goal 小步和实测反馈，将一个关节定位到计划实测角。

    这是数据采集前的定位程序，不调用尚未覆盖该姿态的重力模型。每一步都
    检查硬件校准行程、温度、进展和反向响应；异常立即停止下发后续命令。
    """
    lo, hi = arm.joint_limits[joint_index]
    target = float(np.clip(target_actual_deg, lo, hi))
    if abs(target - target_actual_deg) > 1e-6:
        raise RuntimeError(f"{SHORT_NAMES[joint_index]} 计划角度超出硬件校准行程")
    goal = np.asarray(goal_vector, dtype=float).copy()
    stalled = wrong_direction = 0
    for step_index in range(160):
        before = arm.get_joint_positions().astype(float)
        remaining = target - before[joint_index]
        if abs(remaining) <= tolerance_deg:
            return arm.get_joint_goals().astype(float), before
        temperature = safe_read(arm.bus, 'Present_Temperature', JOINT_NAMES[joint_index])
        if temperature is not None and temperature >= 60:
            raise RuntimeError(f"{SHORT_NAMES[joint_index]} 温度 {temperature}°C，停止自动定位")
        direction = float(np.sign(remaining))
        command = arm.get_joint_goals().astype(float)
        command[joint_index] = float(np.clip(
            command[joint_index] + direction * max_goal_step_deg, lo, hi
        ))
        if abs(command[joint_index] - goal[joint_index]) < 1e-6 and abs(remaining) > tolerance_deg:
            raise RuntimeError(f"{SHORT_NAMES[joint_index]} 已到 Goal 行程边界但未达到计划实测角")
        arm.set_joint_positions(command)
        after, _, _ = wait_until_settled(arm, settle_timeout)
        actual_delta = after[joint_index] - before[joint_index]
        new_remaining = target - after[joint_index]
        print(
            f"自动定位 {SHORT_NAMES[joint_index]}：实测 {after[joint_index]:+.2f}° / "
            f"计划 {target:+.2f}°，Goal步 {command[joint_index] - goal[joint_index]:+.2f}°，"
            f"实际步 {actual_delta:+.2f}°，温度 {temperature if temperature is not None else '?'}°C"
        )
        if abs(actual_delta) >= 0.12 and np.sign(actual_delta) != np.sign(remaining):
            wrong_direction += 1
        else:
            wrong_direction = 0
        if abs(new_remaining) >= abs(remaining) - 0.08:
            stalled += 1
        else:
            stalled = 0
        if wrong_direction >= 2:
            raise RuntimeError(f"{SHORT_NAMES[joint_index]} 连续向错误方向响应，停止自动定位")
        if stalled >= 5:
            raise RuntimeError(f"{SHORT_NAMES[joint_index]} 连续5步未取得足够进展，停止自动定位")
        goal = command
    raise RuntimeError(f"{SHORT_NAMES[joint_index]} 自动定位超出最大步数")


def move_workspace_pose(
    arm: LeftArmInterface, goal_vector: np.ndarray, pose: dict, args
) -> tuple[np.ndarray, np.ndarray]:
    """按 ID3 → ID4 → ID2 顺序到达观测工作区姿态。"""
    targets = {1: pose['id2_deg'], 2: pose['id3_deg'], 3: pose['id4_deg']}
    goal = np.asarray(goal_vector, dtype=float).copy()
    actual = arm.get_joint_positions().astype(float)
    for joint_index in (2, 3, 1):
        print(f"\n自动到位 {SHORT_NAMES[joint_index]} -> {targets[joint_index]:+.1f}°")
        goal, actual = move_axis_to_measured_angle(
            arm, goal, joint_index, targets[joint_index], args.auto_step_deg,
            args.settle_timeout, args.auto_tolerance_deg,
        )
    return goal, actual

def telemetry(arm: LeftArmInterface, joint_name: str, prefix: str) -> dict:
    return {
        f"{prefix}_load": safe_read(arm.bus, "Present_Load", joint_name),
        f"{prefix}_current": safe_read(arm.bus, "Present_Current", joint_name),
        f"{prefix}_voltage": safe_read(arm.bus, "Present_Voltage", joint_name),
        f"{prefix}_temperature": safe_read(arm.bus, "Present_Temperature", joint_name),
        f"{prefix}_moving": safe_read(arm.bus, "Moving", joint_name),
    }


def run_factorial_mode(
    arm: LeftArmInterface,
    args,
    joint_index: int,
    joint_name: str,
    csv_path: Path,
    npz_path: Path,
    metadata_path: Path,
    first_actual: np.ndarray,
    first_goal: np.ndarray,
):
    """采集初始角、命令幅度、其余关节姿态三因素数据。"""
    baseline_offsets = sorted(set(args.baseline_offsets))
    deltas = sorted(set(args.deltas))
    if any(abs(value) > 12.0 for value in baseline_offsets):
        raise ValueError("基准偏移绝对值不能超过12°")
    if any(value < 0.5 or value > 5.0 for value in deltas):
        raise ValueError("试验变化幅度必须在0.5°到5°之间")
    if not 1 <= args.pose_count <= 80:
        raise ValueError("--pose-count必须在1到80之间")
    if not 1.0 <= args.preload <= 5.0:
        raise ValueError("--preload必须在1°到5°之间")

    fieldnames = [
        "pose_index", "trial", "time_iso", "joint", "approach_direction",
        "baseline_offset_deg", "baseline_goal_deg", "initial_actual_deg",
        "command_delta_goal_deg", "target_goal_deg", "final_actual_deg",
        "actual_delta_deg", "response_ratio", "initial_actual_minus_goal_deg",
        "final_actual_minus_goal_deg", "initial_settled", "final_settled",
        "initial_settle_seconds", "final_settle_seconds",
        "initial_load", "initial_current", "initial_voltage",
        "initial_temperature", "initial_moving", "final_load", "final_current",
        "final_voltage", "final_temperature", "final_moving",
    ]
    fieldnames += [f"initial_actual_{name}_deg" for name in SHORT_NAMES]
    fieldnames += [f"final_actual_{name}_deg" for name in SHORT_NAMES]
    fieldnames += [f"held_goal_{name}_deg" for name in SHORT_NAMES]

    rows = []
    current_actual = first_actual.astype(float)
    current_goal = first_goal.astype(float)
    cal_lo, cal_hi = arm.joint_limits[joint_index]
    margin = 1.0
    trial_number = 0

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        for pose_index in range(args.pose_count):
            planned = args.workspace_poses[pose_index] if args.workspace_poses else None
            if planned:
                print("\n计划姿态 %d/%d：ID2=%+.1f°, ID3=%+.1f°, ID4=%+.1f°" % (
                    pose_index + 1, args.pose_count, planned["id2_deg"], planned["id3_deg"], planned["id4_deg"]
                ))
            if pose_index > 0:
                if args.auto_position:
                    print("自动定位下一计划姿态...")
                    current_goal, current_actual = move_workspace_pose(
                        arm, current_goal, planned, args
                    )
                else:
                    input("\n请扶住机械臂，按回车松开扭矩以手动调整下一种其余关节姿态...")
                    arm.release_torque()
                    input(
                        "请手动调整ID2初始位置以及ID3/ID4等其余关节姿态；"
                        "扶稳后按回车重新锁定..."
                    )
                    hold_q = arm.get_joint_positions().astype(float)
                    arm.lock_current_pose(hold_q)
                    input("姿态已锁定，请慢慢松手，确认稳定后按回车采集该姿态...")
                    current_actual, _, _ = wait_until_settled(arm, args.settle_timeout)
                    current_goal = arm.get_joint_goals().astype(float)

            pose_goal = current_goal.copy()
            pose_actual = current_actual.copy()
            if planned:
                expected = np.array([planned["id2_deg"], planned["id3_deg"], planned["id4_deg"]])
                measured = pose_actual[[1, 2, 3]]
                error = np.abs(measured - expected)
                if np.max(error) > args.pose_tolerance_deg:
                    raise RuntimeError(
                        "计划姿态与实测不符，拒绝开始扫描："
                        f"期望 ID2/3/4={expected.tolist()}°，实测={measured.round(2).tolist()}°，"
                        f"最大误差={np.max(error):.2f}°（容许{args.pose_tolerance_deg:.1f}°）"
                    )
            center_goal = float(pose_goal[joint_index])
            baselines = [center_goal + value for value in baseline_offsets]
            max_delta = max(deltas)
            required_lo = min(baselines) - max(args.preload, max_delta)
            required_hi = max(baselines) + max(args.preload, max_delta)
            if required_lo < cal_lo + margin or required_hi > cal_hi - margin:
                print(
                    f"跳过姿态{pose_index}：试验计划超出校准安全范围 "
                    f"需要[{required_lo:.1f},{required_hi:.1f}]°，"
                    f"安全范围[{cal_lo+margin:.1f},{cal_hi-margin:.1f}]°",
                    flush=True,
                )
                continue

            total_trials = len(baselines) * len(deltas) * 2
            print("\n" + "=" * 72)
            print(f"姿态组 {pose_index + 1}/{args.pose_count}")
            print(
                "其他关节实际角: "
                + ", ".join(
                    f"{name}={value:+.2f}°"
                    for name, value in zip(SHORT_NAMES, pose_actual)
                )
            )
            print(
                f"ID2中心Goal={center_goal:+.2f}°, 基准偏移={baseline_offsets}, "
                f"变化幅度={deltas}, 本组试验={total_trials}"
            )
            if args.auto_position:
                print("自动定位已完成，开始该姿态组的小步采样。")
            else:
                input("确认周围无障碍后按回车开始该姿态组...")

            for baseline_offset, baseline_goal in zip(baseline_offsets, baselines):
                for delta in deltas:
                    for sign in (1.0, -1.0):
                        # 正向试验从基准下方接近；反向试验从基准上方接近，
                        # 让回差初始状态成为明确的独立变量。
                        approach_goal = baseline_goal - sign * args.preload
                        current_goal, _ = move_selected_goal(
                            arm, current_goal, joint_index, approach_goal,
                            args.approach_step, args.settle_timeout,
                        )
                        current_goal, _ = move_selected_goal(
                            arm, current_goal, joint_index, baseline_goal,
                            args.approach_step, args.settle_timeout,
                        )
                        initial_actual, initial_time, initial_settled = wait_until_settled(
                            arm, args.settle_timeout
                        )
                        baseline_goal_read = float(
                            arm.get_joint_goals()[joint_index]
                        )
                        initial_value = float(initial_actual[joint_index])
                        initial_telemetry = telemetry(arm, joint_name, "initial")

                        command_delta = sign * delta
                        target_goal = baseline_goal + command_delta
                        command = arm.get_joint_goals().astype(float)
                        command[joint_index] = target_goal
                        arm.set_joint_positions(command)
                        final_actual, final_time, final_settled = wait_until_settled(
                            arm, args.settle_timeout
                        )
                        final_goal = arm.get_joint_goals().astype(float)
                        final_value = float(final_actual[joint_index])
                        final_goal_value = float(final_goal[joint_index])
                        actual_delta = final_value - initial_value
                        ratio = actual_delta / command_delta
                        final_telemetry = telemetry(arm, joint_name, "final")

                        row = {
                            "pose_index": pose_index + args.pose_index_offset,
                            "trial": trial_number,
                            "time_iso": datetime.now().isoformat(timespec="seconds"),
                            "joint": args.joint,
                            "approach_direction": "from_below" if sign > 0 else "from_above",
                            "baseline_offset_deg": baseline_offset,
                            "baseline_goal_deg": baseline_goal_read,
                            "initial_actual_deg": initial_value,
                            "command_delta_goal_deg": command_delta,
                            "target_goal_deg": final_goal_value,
                            "final_actual_deg": final_value,
                            "actual_delta_deg": actual_delta,
                            "response_ratio": ratio,
                            "initial_actual_minus_goal_deg": initial_value - baseline_goal_read,
                            "final_actual_minus_goal_deg": final_value - final_goal_value,
                            "initial_settled": int(initial_settled),
                            "final_settled": int(final_settled),
                            "initial_settle_seconds": initial_time,
                            "final_settle_seconds": final_time,
                            **initial_telemetry,
                            **final_telemetry,
                        }
                        row.update({
                            f"initial_actual_{name}_deg": float(value)
                            for name, value in zip(SHORT_NAMES, initial_actual)
                        })
                        row.update({
                            f"final_actual_{name}_deg": float(value)
                            for name, value in zip(SHORT_NAMES, final_actual)
                        })
                        row.update({
                            f"held_goal_{name}_deg": float(value)
                            for name, value in zip(SHORT_NAMES, pose_goal)
                        })
                        writer.writerow(row)
                        csv_file.flush()
                        rows.append(row)
                        trial_number += 1
                        current_goal = final_goal.copy()
                        current_actual = final_actual.copy()

                        print(
                            f"[{trial_number:03d}] pose={pose_index}, "
                            f"初始实际={initial_value:+.2f}°, ΔGoal={command_delta:+.2f}°, "
                            f"Δ实际={actual_delta:+.2f}°, 比例={ratio:+.2f}, "
                            f"方向={row['approach_direction']}"
                        )
                        temperature = final_telemetry["final_temperature"]
                        if temperature is not None and temperature >= 60:
                            raise RuntimeError(f"舵机温度达到{temperature}°C，停止试验")

            current_goal, current_actual = move_selected_goal(
                arm, current_goal, joint_index, center_goal,
                args.approach_step, args.settle_timeout,
            )

    if not rows:
        raise RuntimeError("没有获得多因素试验数据")
    np.savez(
        npz_path,
        pose_index=np.array([int(row["pose_index"]) for row in rows]),
        initial_actual_deg=np.array([row["initial_actual_deg"] for row in rows], dtype=float),
        command_delta_goal_deg=np.array([row["command_delta_goal_deg"] for row in rows], dtype=float),
        actual_delta_deg=np.array([row["actual_delta_deg"] for row in rows], dtype=float),
        response_ratio=np.array([row["response_ratio"] for row in rows], dtype=float),
        initial_all_actual_deg=np.array([
            [row[f"initial_actual_{name}_deg"] for name in SHORT_NAMES] for row in rows
        ], dtype=float),
        held_all_goal_deg=np.array([
            [row[f"held_goal_{name}_deg"] for name in SHORT_NAMES] for row in rows
        ], dtype=float),
        approach_direction=np.array([row["approach_direction"] for row in rows]),
    )
    metadata = {
        "mode": "factorial",
        "joint": args.joint,
        "created": datetime.now().isoformat(timespec="seconds"),
        "pose_count": args.pose_count,
        "pose_index_offset": args.pose_index_offset,
        "pose_plan": str(args.pose_plan) if args.pose_plan else None,
        "pose_tolerance_deg": args.pose_tolerance_deg if args.pose_plan else None,
        "baseline_offsets_deg": baseline_offsets,
        "command_deltas_deg": deltas,
        "preload_deg": args.preload,
        "approach_step_deg": args.approach_step,
        "samples": len(rows),
        "factors": [
            "initial_actual_joint_angle",
            "commanded_goal_delta",
            "all_other_joint_actual_and_goal_angles",
            "approach_direction_hysteresis_state",
        ],
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n多因素采集完成:")
    print(f"  样本数: {len(rows)}")
    print(f"  CSV: {csv_path}")
    print(f"  NPZ: {npz_path}")
    print(f"  元数据: {metadata_path}")


def main():
    parser = argparse.ArgumentParser(
        description="采集单关节重力负载下的Goal到实际角度映射"
    )
    parser.add_argument(
        "--joint", choices=TESTABLE_SHORT_NAMES, default="shoulder_lift",
        help="待扫描关节，默认 shoulder_lift",
    )
    parser.add_argument(
        "--mode", choices=("sweep", "factorial"), default="sweep",
        help="sweep=原连续往返扫描；factorial=初始角/变化幅度/其余姿态多因素试验",
    )
    parser.add_argument(
        "--span", type=float, default=8.0,
        help="以启动Goal为中心的单侧扫描范围（度），默认8°，最大15°",
    )
    parser.add_argument(
        "--step", type=float, default=1.0,
        help="相邻Goal最大变化（度），默认1°，允许0.5~3°",
    )
    parser.add_argument(
        "--settle-timeout", type=float, default=6.0,
        help="每个采样点最长稳定等待秒数，默认6秒",
    )
    parser.add_argument(
        "--baseline-offsets", type=parse_float_list, default=[-5.0, 0.0, 5.0],
        help="factorial模式的ID2基准Goal偏移，逗号分隔，默认-5,0,5",
    )
    parser.add_argument(
        "--deltas", type=parse_float_list, default=[0.5, 1.0, 2.0, 3.0, 5.0],
        help="factorial模式的Goal变化幅度，逗号分隔，默认0.5,1,2,3,5",
    )
    parser.add_argument(
        "--preload", type=float, default=3.0,
        help="factorial模式每次从指定方向接近基准的预加载角度，默认3°",
    )
    parser.add_argument(
        "--approach-step", type=float, default=1.0,
        help="factorial模式接近基准时的安全小步角度，默认1°",
    )
    parser.add_argument(
        "--pose-count", type=int, default=1,
        help="factorial模式手动更换其余关节姿态的组数，默认1，最大80",
    )
    parser.add_argument("--pose-plan", type=Path, default=None,
                        help="JSON姿态计划；每项含 id2_deg/id3_deg/id4_deg，逐项人工摆位并核验")
    parser.add_argument("--pose-index-offset", type=int, default=0,
                        help="写入 CSV 的姿态编号偏移；供断点续采保持全局编号")
    parser.add_argument("--pose-tolerance-deg", type=float, default=7.0,
                        help="计划姿态 ID2/ID3/ID4 的最大实测误差，默认7°")
    parser.add_argument("--auto-position", action="store_true",
                        help="自动以受限小步定位每个计划姿态；未指定时保持人工摆位")
    parser.add_argument("--auto-step-deg", type=float, default=2.0,
                        help="自动定位每步 Goal 最大变化，默认2°")
    parser.add_argument("--auto-tolerance-deg", type=float, default=2.5,
                        help="自动定位到计划实测角的容许误差，默认2.5°")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="无人值守：跳过交互确认；结束时扭矩保持断开（不松力坠落）",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if os.environ.get("GRAVITY_AUTO_CONFIRM", "").strip() in {"1", "true", "yes", "AUTO"}:
        args.yes = True

    if not 0.5 <= args.step <= 3.0:
        raise ValueError("--step必须在0.5°到3°之间")
    if not 0.5 <= args.approach_step <= 2.0:
        raise ValueError("--approach-step必须在0.5°到2°之间")
    if not 1.0 <= args.span <= 15.0:
        raise ValueError("--span必须在1°到15°之间")
    if not 2.0 <= args.settle_timeout <= 15.0:
        raise ValueError("--settle-timeout必须在2到15秒之间")

    if args.pose_index_offset < 0:
        raise ValueError("--pose-index-offset 不能为负")
    if args.pose_tolerance_deg <= 0 or args.pose_tolerance_deg > 15:
        raise ValueError("--pose-tolerance-deg 必须在 0 到 15°")
    if not 0.5 <= args.auto_step_deg <= 2.0:
        raise ValueError("--auto-step-deg 必须在 0.5 到 2°")
    if not 0.5 <= args.auto_tolerance_deg <= 5.0:
        raise ValueError("--auto-tolerance-deg 必须在 0.5 到 5°")
    args.workspace_poses = load_pose_plan(args.pose_plan) if args.pose_plan else None
    if args.workspace_poses:
        args.pose_count = len(args.workspace_poses)

    joint_index = SHORT_NAMES.index(args.joint)
    joint_name = JOINT_NAMES[joint_index]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(__file__).resolve().parent / "gravity_identification"
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output or output_dir / f"{args.joint}_{args.mode}_{timestamp}.csv"
    csv_path = csv_path.expanduser().resolve()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path = csv_path.with_suffix(".npz")
    metadata_path = csv_path.with_suffix(".json")

    print("=" * 72)
    print("  重力/回差映射采集")
    print("=" * 72)
    print(f"测试关节: {args.joint} ({joint_name}), 模式: {args.mode}")
    print("警告：扫描期间不要触碰机械臂；程序结束松开扭矩前必须扶住机械臂。")

    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    locked = False
    initial_goal = None
    rows = []

    try:
        arm.connect()
        if args.workspace_poses:
            first = args.workspace_poses[0]
            print(
                "\n第一计划姿态：ID2=%+.1f°, ID3=%+.1f°, ID4=%+.1f°"
                % (first["id2_deg"], first["id3_deg"], first["id4_deg"])
            )
            if not args.auto_position:
                input("请扶住机械臂，按回车关闭扭矩并手动摆到第一计划姿态...")
                arm.release_torque()
                input("摆好并扶稳后按回车重新锁定；程序会读取实测 ID2/ID3/ID4 并核验...")
        hold_q = arm.get_joint_positions().astype(float)
        arm.lock_current_pose(hold_q)
        locked = True
        initial_goal = arm.get_joint_goals().astype(float)
        if args.workspace_poses and args.auto_position:
            if args.yes:
                print("无人值守确认：GRAVITY_AUTO_CONFIRM/--yes 已启用，开始自动定位。")
            else:
                token = input(
                    "确认所有计划姿态路径均无障碍，输入 AUTO_WORKSPACE_CALIBRATION 开始： "
                ).strip()
                if token != "AUTO_WORKSPACE_CALIBRATION":
                    print("已取消自动定位。")
                    return
            initial_goal, hold_q = move_workspace_pose(
                arm, initial_goal, args.workspace_poses[0], args
            )

        if args.auto_position:
            print("自动定位完成，等待机械臂稳定后读取扫描基准...")
        elif args.yes:
            print("无人值守：跳过松手确认，直接读扫描基准…")
        else:
            input("\n姿态已锁定。请慢慢松手，确认稳定后按回车读取扫描基准...")
        settled_q, settle_time, settled = wait_until_settled(
            arm, args.settle_timeout
        )
        print(
            "稳定后实际角度: "
            + ", ".join(
                f"{short}={value:+.2f}°"
                for short, value in zip(SHORT_NAMES, settled_q)
            )
        )
        print(f"基准稳定等待={settle_time:.2f}s, 稳定判定={'是' if settled else '否'}")

        if args.mode == "factorial":
            run_factorial_mode(
                arm, args, joint_index, joint_name,
                csv_path, npz_path, metadata_path,
                settled_q, initial_goal,
            )
            if args.yes:
                print("无人值守：采集结束，扭矩保持断开（不松力）。")
            else:
                input("\n请扶住机械臂，按回车关闭扭矩...")
            return

        cal_lo, cal_hi = arm.joint_limits[joint_index]
        margin = 1.0
        center_goal = float(initial_goal[joint_index])
        lo = max(center_goal - args.span, cal_lo + margin)
        hi = min(center_goal + args.span, cal_hi - margin)
        if hi - lo < 2.0:
            raise RuntimeError("校准范围内可用扫描区间不足2°")
        schedule = build_schedule(center_goal, lo, hi, args.step)

        print("\n即将扫描绝对Goal角度:")
        print(
            f"  中心={center_goal:+.2f}°, 范围=[{lo:+.2f}°, {hi:+.2f}°], "
            f"采样点（含往返）={len(schedule)}"
        )
        print("  扫描路径: 中心 → 低端 → 高端 → 低端 → 中心")
        if args.yes:
            print("无人值守：跳过扫前确认。")
        else:
            input("确认机械臂周围无障碍，并准备好急停/Ctrl+C后按回车开始...")

        fieldnames = [
            "sample", "time_iso", "joint", "direction", "settled",
            "settle_seconds", "goal_deg", "actual_deg", "actual_minus_goal_deg",
            "delta_goal_deg", "delta_actual_deg", "local_response_ratio",
            "raw_goal", "raw_present", "present_load", "present_current",
            "present_voltage", "present_temperature", "moving",
        ]
        fieldnames += [f"actual_{name}_deg" for name in SHORT_NAMES]
        fieldnames += [f"goal_{name}_deg" for name in SHORT_NAMES]

        previous_goal = None
        previous_actual = None
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()

            for sample_index, target_goal in enumerate(schedule):
                command = initial_goal.copy()
                command[joint_index] = target_goal
                arm.set_joint_positions(command)
                actual_q, elapsed, is_settled = wait_until_settled(
                    arm, args.settle_timeout
                )
                goal_q = arm.get_joint_goals().astype(float)
                actual = float(actual_q[joint_index])
                goal = float(goal_q[joint_index])
                delta_goal = 0.0 if previous_goal is None else goal - previous_goal
                delta_actual = 0.0 if previous_actual is None else actual - previous_actual
                ratio = (
                    delta_actual / delta_goal if abs(delta_goal) > 1e-9 else float("nan")
                )

                row = {
                    "sample": sample_index,
                    "time_iso": datetime.now().isoformat(timespec="seconds"),
                    "joint": args.joint,
                    "direction": direction_name(delta_goal),
                    "settled": int(is_settled),
                    "settle_seconds": round(elapsed, 3),
                    "goal_deg": goal,
                    "actual_deg": actual,
                    "actual_minus_goal_deg": actual - goal,
                    "delta_goal_deg": delta_goal,
                    "delta_actual_deg": delta_actual,
                    "local_response_ratio": ratio,
                    "raw_goal": safe_read(arm.bus, "Goal_Position", joint_name),
                    "raw_present": safe_read(arm.bus, "Present_Position", joint_name),
                    "present_load": safe_read(arm.bus, "Present_Load", joint_name),
                    "present_current": safe_read(arm.bus, "Present_Current", joint_name),
                    "present_voltage": safe_read(arm.bus, "Present_Voltage", joint_name),
                    "present_temperature": safe_read(arm.bus, "Present_Temperature", joint_name),
                    "moving": safe_read(arm.bus, "Moving", joint_name),
                }
                row.update(
                    {f"actual_{short}_deg": float(value) for short, value in zip(SHORT_NAMES, actual_q)}
                )
                row.update(
                    {f"goal_{short}_deg": float(value) for short, value in zip(SHORT_NAMES, goal_q)}
                )
                writer.writerow(row)
                csv_file.flush()
                rows.append(row)

                ratio_text = "n/a" if not np.isfinite(ratio) else f"{ratio:+.2f}"
                print(
                    f"[{sample_index + 1:02d}/{len(schedule):02d}] "
                    f"{row['direction']}: Goal={goal:+.2f}°, Actual={actual:+.2f}°, "
                    f"静差={actual-goal:+.2f}°, 局部响应比={ratio_text}, "
                    f"稳定={'是' if is_settled else '否'}"
                )

                temperature = row["present_temperature"]
                if temperature is not None and temperature >= 60:
                    raise RuntimeError(f"舵机温度达到{temperature}°C，停止扫描")
                if not cal_lo <= actual <= cal_hi:
                    raise RuntimeError("实测角度超出校准范围，停止扫描")

                previous_goal = goal
                previous_actual = actual

        numeric = lambda key: np.array([float(row[key]) for row in rows], dtype=float)
        directions = np.array([row["direction"] for row in rows])
        actual_values = numeric("actual_deg")
        goal_values = numeric("goal_deg")
        npz_payload = dict(
            joint=np.array(args.joint),
            goal_deg=goal_values,
            actual_deg=actual_values,
            actual_minus_goal_deg=numeric("actual_minus_goal_deg"),
            delta_goal_deg=numeric("delta_goal_deg"),
            delta_actual_deg=numeric("delta_actual_deg"),
            direction=directions,
            all_actual_deg=np.array(
                [[row[f"actual_{short}_deg"] for short in SHORT_NAMES] for row in rows],
                dtype=float,
            ),
            all_goal_deg=np.array(
                [[row[f"goal_{short}_deg"] for short in SHORT_NAMES] for row in rows],
                dtype=float,
            ),
        )
        # 正反方向分别排序，后续可直接：
        # np.interp(期望实际角, inverse_*_actual_deg, inverse_*_goal_deg)
        for direction in ("increasing_goal", "decreasing_goal"):
            mask = directions == direction
            order = np.argsort(actual_values[mask])
            prefix = "inverse_increasing" if direction.startswith("increasing") else "inverse_decreasing"
            npz_payload[f"{prefix}_actual_deg"] = actual_values[mask][order]
            npz_payload[f"{prefix}_goal_deg"] = goal_values[mask][order]
        np.savez(npz_path, **npz_payload)
        metadata = {
            "joint": args.joint,
            "joint_full_name": joint_name,
            "created": datetime.now().isoformat(timespec="seconds"),
            "span_deg": args.span,
            "max_step_deg": args.step,
            "settle_timeout_s": args.settle_timeout,
            "calibration_limits_deg": [float(cal_lo), float(cal_hi)],
            "center_goal_deg": center_goal,
            "scan_limits_deg": [lo, hi],
            "initial_actual_deg": settled_q.tolist(),
            "initial_goal_deg": initial_goal.tolist(),
            "samples": len(rows),
        }
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        errors = numeric("actual_minus_goal_deg")
        valid_ratios = numeric("local_response_ratio")
        valid_ratios = valid_ratios[np.isfinite(valid_ratios)]
        print("\n采集完成:")
        print(f"  静差范围: {np.min(errors):+.2f}° ~ {np.max(errors):+.2f}°")
        if valid_ratios.size:
            print(f"  局部响应比中位数: {np.median(valid_ratios):+.2f}")
        print(f"  CSV: {csv_path}")
        print(f"  NPZ: {npz_path}")
        print(f"  元数据: {metadata_path}")
        if args.yes:
            print("无人值守：采集结束，扭矩保持断开（不松力）。")
        else:
            input("\n请扶住机械臂，按回车关闭扭矩...")

    except KeyboardInterrupt:
        print("\n收到Ctrl+C，立即进入安全清理")
    finally:
        # 正常扫描路径本身已逐步返回中心Goal。异常中止时不自动远距离回中。
        # --yes：扭矩保持断开，避免无人时松力坠落；交互模式仍可 disconnect 松力。
        try:
            if getattr(args, "yes", False):
                try:
                    arm.bus.disconnect(disable_torque=False)
                except Exception:
                    arm.disconnect()
            else:
                arm.disconnect()
        except Exception as exc:
            print(f"警告：关闭扭矩/断开连接失败: {exc}")


if __name__ == "__main__":
    main()
