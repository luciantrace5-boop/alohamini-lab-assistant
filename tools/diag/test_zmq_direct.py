#!/usr/bin/env python3
"""直接测试 ZMQ 发送"""
import zmq
import time

ZMQ_ADDR = "tcp://127.0.0.1:5555"

print(f"连接 ZMQ: {ZMQ_ADDR}")
ctx = zmq.Context()
sock = ctx.socket(zmq.PUSH)
sock.connect(ZMQ_ADDR)

# 测试1: 不带 type 的格式（和 GUI 手动按钮一样）
print("\n=== 测试1: GUI 手动按钮格式（无 type）===")
cmd1 = {"x.vel": 0.15, "y.vel": 0.0, "theta.vel": 0.0}
print(f"发送: {cmd1}")
sock.send_json(cmd1)
print("已发送")
time.sleep(1)

# 测试2: 带 type 的格式（executor 用的）
print("\n=== 测试2: executor 格式（有 type）===")
cmd2 = {"type": "base_move", "x.vel": 0.12, "y.vel": 0.0, "theta.vel": 0.0}
print(f"发送: {cmd2}")
sock.send_json(cmd2)
print("已发送")
time.sleep(1)

# 停止
print("\n=== 发送停止 ===")
cmd3 = {"type": "stop"}
print(f"发送: {cmd3}")
sock.send_json(cmd3)

print("\n=== 完成 ===")
sock.close()
ctx.term()
