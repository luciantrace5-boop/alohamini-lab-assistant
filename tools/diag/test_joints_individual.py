#!/usr/bin/env python3
"""
单关节测试脚本 - 逐个检查舵机ID和运动方向

用法:
1. 连接左臂
2. 运行: PYTHONPATH=src python test_joints_individual.py
3. 按提示输入舵机编号和目标角度
4. 观察实际运动方向，和对照表对比
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.home() / "lerobot_alohamini_lite/src"))

import json
from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode
from lerobot.motors import Motor, MotorNormMode, MotorCalibration

# ---------------------------------------------------------------------------
# 舵机配置（当前使用的ID映射）
# ---------------------------------------------------------------------------
MOTORS = {
    1: ("shoulder_pan",  "肩旋转（左右摆动）"),
    2: ("shoulder_lift", "肩抬起（上下摆动）"),
    3: ("elbow_flex",    "肘弯曲（前臂屈伸）"),
    4: ("wrist_flex",    "腕弯曲（手腕俯仰）"),
    5: ("wrist_yaw",     "腕旋转（左右转动）"),
    6: ("wrist_roll",    "腕滚动（拧转）"),
    7: ("gripper",       "夹爪（开合）"),
}

# 理论方向对照表（供用户验证）
DIRECTION_TABLE = """
┌─────┬───────────────┬────────────────────────┬──────────────────────────┐
│ ID  │ 名称          │ 角度增大时理论方向      │ 你需要确认的实际方向      │
├─────┼───────────────┼────────────────────────┼──────────────────────────┤
│  1  │ shoulder_pan  │ 手臂向右旋转（实测）    │ □向右                  │
│  2  │ shoulder_lift │ 手臂向下（实测）        │ □向下                  │
│  3  │ elbow_flex    │ 前臂向下，右侧看顺时针  │ □向下                  │
│  4  │ wrist_flex    │ 手掌往下翻转（实测）    │ □向下                  │
│  5  │ wrist_roll    │ 翻转手掌顺时针（实测）  │ □顺时针                │
│  6  │ gripper       │ 角度增大=张开（实测）   │ □张开                  │
│  7  │ wrist_yaw     │ 往右边挥（实测）        │ □向右                  │
└─────┴───────────────┴────────────────────────┴──────────────────────────┘
"""

LEFT_ARM_PORT = "/dev/ttyACM0"


def connect_arm():
    # 实测硬件映射：5=roll, 6=gripper, 7=yaw
    motors = {
        "arm_left_shoulder_pan":  Motor(1, "sts3215", MotorNormMode.DEGREES),
        "arm_left_shoulder_lift": Motor(2, "sts3215", MotorNormMode.DEGREES),
        "arm_left_elbow_flex":    Motor(3, "sts3215", MotorNormMode.DEGREES),
        "arm_left_wrist_flex":    Motor(4, "sts3215", MotorNormMode.DEGREES),
        "arm_left_wrist_yaw":     Motor(7, "sts3215", MotorNormMode.DEGREES),
        "arm_left_wrist_roll":    Motor(5, "sts3215", MotorNormMode.DEGREES),
        "arm_left_gripper":       Motor(6, "sts3215", MotorNormMode.DEGREES),
    }

    # 加载校准文件
    calib_path = Path.home() / ".cache/huggingface/lerobot/calibration/robots/alohamini/AlohaMiniRobot.json"
    calibration = None
    if calib_path.exists():
        with open(calib_path) as f:
            raw_calib = json.load(f)
        calibration = {}
        for name, data in raw_calib.items():
            if name in motors:
                calibration[name] = MotorCalibration(
                    id=data["id"],
                    drive_mode=data["drive_mode"],
                    homing_offset=data["homing_offset"],
                    range_min=data["range_min"],
                    range_max=data["range_max"],
                )
        print("✅ 已加载舵机校准文件")

    bus = FeetechMotorsBus(
        port=LEFT_ARM_PORT,
        motors=motors,
        calibration=calibration,
    )
    bus.connect()
    print("✅ 左臂已连接")
    return bus


def read_all_positions(bus):
    """读取所有舵机当前角度"""
    try:
        result = {}
        for jid in range(1, 8):
            name = get_motor_name_by_id(jid)
            val = bus.read("Present_Position", name)
            result[name] = float(val)
        return result
    except Exception as e:
        print(f"读取失败: {e}")
        return {}


def set_single_joint(bus, motor_name, angle_deg):
    """设置单个关节角度"""
    try:
        bus.write("Goal_Position", motor_name, angle_deg)
        return True
    except Exception as e:
        print(f"写入失败: {e}")
        return False


def get_motor_name_by_id(joint_id):
    name_cn = MOTORS[joint_id][0]
    return f"arm_left_{name_cn}"


def main():
    print("=" * 70)
    print("  单关节测试脚本")
    print("=" * 70)
    print(DIRECTION_TABLE)
    print("=" * 70)
    print("\n用法:")
    print("  输入舵机编号 (1-7) 和 目标角度")
    print("  例如: '3 45' 表示让3号舵机(elbow)转到45度")
    print("  输入 'r' 读取所有当前角度")
    print("  输入 'q' 退出")
    print("  输入 'swing ID' 让某个舵机在当前位置 ±15° 摆动测试")
    print("=" * 70)

    bus = connect_arm()

    while True:
        print("\n" + "-" * 50)
        cmd = input("命令 (ID 角度 / r / swing ID / q): ").strip().lower()

        if cmd == 'q':
            break

        if cmd == 'r':
            pos = read_all_positions(bus)
            print("\n当前角度:")
            for jid in range(1, 8):
                name, desc = MOTORS[jid]
                key = f"arm_left_{name}"
                val = pos.get(key, "N/A")
                print(f"  ID{jid} {name:15s}: {val}")
            continue

        if cmd.startswith('swing'):
            parts = cmd.split()
            if len(parts) != 2:
                print("用法: swing 3")
                continue
            try:
                jid = int(parts[1])
                if jid not in MOTORS:
                    print("ID 必须是 1-7")
                    continue
            except ValueError:
                print("用法: swing 3")
                continue

            name, desc = MOTORS[jid]
            motor_name = get_motor_name_by_id(jid)

            print(f"\n🔁 让 ID{jid} ({name}: {desc}) 摆动测试")
            print("按 Ctrl+C 停止摆动")

            try:
                while True:
                    # 读取当前位置
                    current = float(bus.read("Present_Position", motor_name))

                    # 在当前位置 ±15° 摆动
                    for offset in [+15, -15, +15, -15]:
                        target = current + offset
                        # 限制在合理范围
                        target = max(-160, min(160, target))
                        print(f"  {name}: {current:.1f}° -> {target:.1f}°")
                        set_single_joint(bus, motor_name, target)
                        time.sleep(1.0)
            except KeyboardInterrupt:
                print("\n停止摆动")
            continue

        # 普通命令: ID 角度
        parts = cmd.split()
        if len(parts) != 2:
            print("用法: '3 45' 或 'r' 或 'swing 3' 或 'q'")
            continue

        try:
            jid = int(parts[0])
            angle = float(parts[1])
        except ValueError:
            print("格式错误，例如: '3 45'")
            continue

        if jid not in MOTORS:
            print("ID 必须是 1-7")
            continue

        name, desc = MOTORS[jid]
        motor_name = get_motor_name_by_id(jid)

        print(f"\n🎯 ID{jid} ({name}: {desc})")
        print(f"   目标角度: {angle}°")

        # 先读取当前角度
        try:
            current = float(bus.read("Present_Position", motor_name))
            print(f"   当前角度: {current:.1f}°")
            print(f"   变化量: {angle - current:+.1f}°")
        except Exception:
            pass

        confirm = input("   确认发送? (y/n): ").strip().lower()
        if confirm == 'y':
            set_single_joint(bus, motor_name, angle)
            print(f"   ✅ 已发送到 ID{jid}")
            time.sleep(0.5)
            try:
                actual = float(bus.read("Present_Position", motor_name))
                print(f"   实际角度: {actual:.1f}°")
            except Exception:
                pass
        else:
            print("   已取消")

    print("\n断开连接...")
    bus.disconnect()
    print("已断开")


if __name__ == "__main__":
    main()
