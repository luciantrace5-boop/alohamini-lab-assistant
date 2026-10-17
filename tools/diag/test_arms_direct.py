#!/usr/bin/env python3
"""
直接测试双臂舵机控制，绕过复杂的 GUI 和观测机制
"""
import zmq
import json
import time

ZMQ_CMD_ADDR = "tcp://127.0.0.1:5555"

def send_cmd(cmd):
    """发送命令到 host"""
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUSH)
    sock.connect(ZMQ_CMD_ADDR)
    print(f"发送: {cmd}")
    sock.send_json(cmd)
    sock.close()
    ctx.term()

def test_single_joint(joint_name, pos):
    """测试单个关节"""
    cmd = {f"{joint_name}.pos": pos}
    send_cmd(cmd)
    print(f"设置 {joint_name} 到位置 {pos}")

def test_all_joints():
    """测试所有双臂关节"""
    # 左臂关节
    left_joints = [
        "arm_left_shoulder_pan",
        "arm_left_shoulder_lift",
        "arm_left_elbow_flex",
        "arm_left_wrist_flex",
        "arm_left_wrist_yaw",
        "arm_left_wrist_roll",
        "arm_left_gripper",
    ]

    # 右臂关节
    right_joints = [
        "arm_right_shoulder_pan",
        "arm_right_shoulder_lift",
        "arm_right_elbow_flex",
        "arm_right_wrist_flex",
        "arm_right_wrist_yaw",
        "arm_right_wrist_roll",
        "arm_right_gripper",
    ]

    print("\n=== 测试左臂 ===")
    for joint in left_joints:
        print(f"\n测试 {joint}")
        test_single_joint(joint, 2000)  # 中间位置
        time.sleep(0.5)
        test_single_joint(joint, 2200)  # 稍微移动
        time.sleep(0.5)
        test_single_joint(joint, 2000)  # 回到中间
        time.sleep(0.5)

    print("\n=== 测试右臂 ===")
    for joint in right_joints:
        print(f"\n测试 {joint}")
        test_single_joint(joint, 2000)
        time.sleep(0.5)
        test_single_joint(joint, 2200)
        time.sleep(0.5)
        test_single_joint(joint, 2000)
        time.sleep(0.5)

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        # 测试指定关节
        joint = sys.argv[1]
        pos = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
        test_single_joint(joint, pos)
    else:
        print("用法:")
        print(f"  {sys.argv[0]}                    # 测试所有关节")
        print(f"  {sys.argv[0]} arm_left_shoulder_pan 2000  # 测试指定关节")
