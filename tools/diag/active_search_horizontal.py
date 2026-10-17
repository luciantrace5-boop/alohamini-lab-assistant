#!/usr/bin/env python3
"""左臂水平主动视觉搜索：最多三次 10° 的安全扫描步长。"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time

import numpy as np

from analyze_lab_scene import DEFAULT_MODEL, analyze, capture_frame
from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT, LeftArmInterface


SHOULDER_PAN = JOINT_NAMES.index("arm_left_shoulder_pan")  # 物理 ID1
DEFAULT_STEP_DEG = 10.0
MAX_STEPS = 3
INCREMENT_DEG = 1.0
INCREMENT_INTERVAL_S = 0.25
LIMIT_MARGIN_DEG = 10.0
MIN_RESPONSE_RATIO = 0.5
REQUIRED_FEATURES = ("光学导轨", "旋转支架", "偏振", "晶体", "检偏器")


def make_prompt(target: str, frame_index: int) -> str:
    return (
        f"这是左臂摄像头的第 {frame_index} 张实验室画面。识别画面物体，并判断目标‘{target}’。"
        "如果同时提供了参考图，参考图在前、当前画面在后；请只根据两图可比对的结构判断，"
        "普通电源、示波器或单个黑色盒子不能单独视为电光效应实验仪。"
        "只有当前画面明确出现参考图中的关键结构才可判定可见：长条光学导轨、多个旋转支架、"
        "偏振片/检偏器或晶体组件；至少指出其中两项。"
        "最后必须单独输出一行 JSON，不要使用 Markdown 代码块，格式严格为："
        '{"target_visible":"yes|no|uncertain","position":"left|center|right|unknown",'
        '"confidence":"low|medium|high","evidence":["明确看到的结构"],"contradictions":["排除理由"]}。'
        "只有看见目标本体时 target_visible 才能为 yes；模糊、遮挡或仅猜测时填写 uncertain。"
    )


def parse_decision(answer: str) -> dict[str, str]:
    matches = re.findall(r"\{[^{}]*\}", answer, flags=re.DOTALL)
    for item in reversed(matches):
        try:
            decision = json.loads(item)
        except json.JSONDecodeError:
            continue
        visible = str(decision.get("target_visible", "uncertain")).lower()
        if visible in {"yes", "no", "uncertain"}:
            evidence = " ".join(map(str, decision.get("evidence", [])))
            feature_hits = sum(1 for feature in REQUIRED_FEATURES if feature in evidence or feature in answer)
            if visible == "yes" and feature_hits < 2:
                print(f"模型声称目标可见，但关键结构证据仅 {feature_hits}/2 项，已保守降级为 uncertain。")
                visible = "uncertain"
            return {"target_visible": visible, "position": str(decision.get("position", "unknown"))}
    # 保守回退：未能解析结构化结论时不把模糊自然语言当作“找到”。
    return {"target_visible": "uncertain", "position": "unknown"}


def inspect(device: str, width: int, height: int, key: str, model: str, target: str, index: int, reference: str | None) -> dict[str, str]:
    image = capture_frame(device, width, height)
    print(f"\n===== 第 {index} 次视觉识别 =====")
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            answer = analyze(image, key, model, make_prompt(target, index), [reference] if reference else None)
            print(answer)
            decision = parse_decision(answer)
            print(f"解析结果：目标={decision['target_visible']}，位置={decision['position']}")
            return decision
        except Exception as exc:
            last_error = exc
            if attempt == 0:
                print("视觉请求异常，正在重试一次...")
                time.sleep(1.0)
    raise RuntimeError(f"第 {index} 次视觉识别失败: {last_error}")


def move_pan_step(arm: LeftArmInterface, reference_q: np.ndarray, requested_step: float) -> np.ndarray:
    current = arm.get_joint_positions().astype(float)
    lo, hi = arm.joint_limits[SHOULDER_PAN]
    safe_lo, safe_hi = lo + LIMIT_MARGIN_DEG, hi - LIMIT_MARGIN_DEG
    requested_target = float(current[SHOULDER_PAN] + requested_step)
    target = float(np.clip(requested_target, safe_lo, safe_hi))
    actual_step = target - float(current[SHOULDER_PAN])
    if abs(actual_step) < 1.0:
        raise RuntimeError("肩部水平关节接近安全限位，停止扫描")

    print(f"ID1: {current[SHOULDER_PAN]:.1f}° → {target:.1f}°")
    before = float(current[SHOULDER_PAN])
    count = max(1, int(np.ceil(abs(actual_step) / INCREMENT_DEG)))
    for value in np.linspace(before, target, count + 1)[1:]:
        goal = reference_q.copy()
        goal[SHOULDER_PAN] = value
        arm.set_joint_positions(goal)
        time.sleep(INCREMENT_INTERVAL_S)

    measured = float(arm.get_joint_positions()[SHOULDER_PAN])
    if abs(measured - before) < abs(actual_step) * MIN_RESPONSE_RATIO:
        raise RuntimeError(
            f"ID1 实际响应不足（目标变化 {actual_step:.1f}°，实测变化 {measured - before:.1f}°），停止扫描"
        )
    reference_q[SHOULDER_PAN] = target
    return reference_q


def main() -> int:
    parser = argparse.ArgumentParser(description="左臂水平主动视觉搜索")
    parser.add_argument("--target", required=True)
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--step-deg", type=float, default=DEFAULT_STEP_DEG)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument(
        "--allow-positive",
        action="store_true",
        help="允许 ID1 正方向扫描；该方向当前可能接近右臂，默认禁止。",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--reference-image", help="目标仪器参考图路径（可选）")
    args = parser.parse_args()

    if not 1 <= args.max_steps <= MAX_STEPS:
        print(f"--max-steps 必须在 1 到 {MAX_STEPS} 之间", file=sys.stderr)
        return 2
    if not 1 <= abs(args.step_deg) <= DEFAULT_STEP_DEG:
        print(f"--step-deg 的绝对值必须在 1 到 {DEFAULT_STEP_DEG:.0f}° 之间", file=sys.stderr)
        return 2
    if args.step_deg > 0 and not args.allow_positive:
        print("已拒绝 ID1 正方向扫描：该方向可能接近右臂。请改用 --step-deg -10。", file=sys.stderr)
        return 2
    api_key = os.environ.get("SILICONFLOW_API_KEY")
    if not api_key:
        print("未找到 SILICONFLOW_API_KEY，请先执行 source ~/.bashrc", file=sys.stderr)
        return 2

    print(
        f"水平主动搜索：目标={args.target}，单步={args.step_deg:+.1f}°，最多 {args.max_steps} 步。"
        "仅控制 ID1；不会抓取、不会移动底盘。"
    )
    print("请确保 /dev/video0 的实时视频服务已停止，且机械臂周围无人、无障碍物。")
    reference = None
    if args.reference_image:
        with open(args.reference_image, "rb") as f:
            reference = base64.b64encode(f.read()).decode("ascii")
        print(f"已加载目标参考图：{args.reference_image}")
    decision = inspect(args.device, args.width, args.height, api_key, args.model, args.target, 1, reference)
    if decision["target_visible"] == "yes":
        print("模型报告目标可能出现，但 4B 模型结果必须人工确认。")
        if input("请查看当前画面；确认确实是目标请输入 FOUND，否则直接回车继续扫描： ").strip().upper() == "FOUND":
            print("已人工确认目标，停止扫描。")
            return 0
        print("未人工确认，按未找到处理。")
    if input("确认安全后输入 SCAN 开始水平扫描；其他输入取消： ").strip() != "SCAN":
        print("已取消，未下发机械臂运动命令。")
        return 0

    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    try:
        arm.connect()
        reference_q = arm.get_joint_positions().astype(float)
        arm.lock_current_pose(reference_q)
        for step in range(1, args.max_steps + 1):
            print(f"\n----- 水平扫描步 {step}/{args.max_steps} -----")
            reference_q = move_pan_step(arm, reference_q, args.step_deg)
            time.sleep(0.5)
            decision = inspect(args.device, args.width, args.height, api_key, args.model, args.target, step + 1, reference)
            if decision["target_visible"] == "yes":
                print("模型报告目标可能出现，但 4B 模型结果必须人工确认。")
                if input("请查看当前画面；确认确实是目标请输入 FOUND，否则直接回车继续： ").strip().upper() == "FOUND":
                    print("已人工确认目标，停止扫描。")
                    return 0
                print("未人工确认，继续下一扫描步。")
        print("达到最大扫描步数，目标尚未被模型确认。")
        return 0
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，停止继续下发动作。")
        return 130
    except Exception as exc:
        print(f"扫描停止：{exc}", file=sys.stderr)
        return 1
    finally:
        try:
            arm.disconnect()
        except Exception as exc:
            print(f"关闭左臂扭矩时出现异常：{exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
