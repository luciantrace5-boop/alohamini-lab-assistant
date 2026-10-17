#!/usr/bin/env python3
"""
直接测试舵机控制 - 发送原始命令并检查响应
"""
import zmq
import json
import time

ZMQ_CMD = "tcp://127.0.0.1:5555"
ZMQ_OBS = "tcp://127.0.0.1:5556"

def test_control():
    ctx = zmq.Context()

    # 命令 socket
    cmd_sock = ctx.socket(zmq.PUSH)
    cmd_sock.connect(ZMQ_CMD)

    # 观测 socket
    obs_sock = ctx.socket(zmq.PULL)
    obs_sock.connect(ZMQ_OBS)

    print("测试舵机控制")
    print("=" * 60)

    # 测试1: 发送单个关节命令
    joint = "arm_left_shoulder_pan"
    test_positions = [0, 10, 0]  # 从0度到10度再回到0度

    for pos in test_positions:
        print(f"\n发送: {joint} = {pos}度")

        # 发送命令（包含底盘速度键以避免 KeyError）
        cmd = {
            f"{joint}.pos": pos,
            "x.vel": 0.0,
            "y.vel": 0.0,
            "theta.vel": 0.0,
        }
        print(f"命令: {cmd}")
        cmd_sock.send_json(cmd)

        # 等待并检查观测数据
        time.sleep(0.5)

        # 尝试读取观测
        try:
            obs = obs_sock.recv_string(flags=zmq.NOBLOCK)
            data = json.loads(obs)
            key = f"{joint}.pos"
            if key in data:
                print(f"当前位置: {data[key]:.2f}度")
            else:
                print(f"观测中无 {key}")
                print(f"可用键: {[k for k in data.keys() if 'arm_' in k][:3]}")
        except zmq.Again:
            print("无观测数据")

        time.sleep(1)

    print("\n测试完成")
    cmd_sock.close()
    obs_sock.close()
    ctx.term()

if __name__ == "__main__":
    test_control()
