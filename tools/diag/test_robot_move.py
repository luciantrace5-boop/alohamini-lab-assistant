#!/usr/bin/env python3
"""直接测试机器人底盘移动，绕过 GUI 和 LLM"""
import zmq
import json
import time

ZMQ_ADDR = "tcp://127.0.0.1:5555"

print(f"连接 ZMQ: {ZMQ_ADDR}")
ctx = zmq.Context()
sock = ctx.socket(zmq.PUSH)
sock.connect(ZMQ_ADDR)

print("\n=== 测试1: 前进1秒 ===")
cmd = {"type": "base_move", "x.vel": 0.12, "y.vel": 0.0, "theta.vel": 0.0}
print(f"发送: {cmd}")
sock.send_json(cmd)
print("等待1秒...")
time.sleep(1)

print("\n=== 测试2: 停止 ===")
cmd = {"type": "stop"}
print(f"发送: {cmd}")
sock.send_json(cmd)

print("\n=== 测试完成 ===")
sock.close()
ctx.term()
