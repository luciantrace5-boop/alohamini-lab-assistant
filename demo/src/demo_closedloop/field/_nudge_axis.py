#!/usr/bin/env python3
"""标定用：单次、带硬上限的底盘点动（某一个轴、一个符号、很短）。

用途只有 T02 底盘方向标定：轮子架空时点动，看清楚"这台机器上 x.vel=+ 到底往哪走"。
它不是通用运动接口——chassis_forward.py 才是（它要求 CHASSIS_FORWARD_MAPPING_CONFIRMED=1）。

安全设计（针对本项目已踩过的坑）：
  * 只发一个轴，另外两个轴恒 0；
  * 速度/时长有硬上限，超了直接拒绝，不接受命令行放宽；
  * 默认是 dry-run，只打印将发什么；必须显式加 --go 才真的发；
  * 发送前先确认 5555 有人在听（ZMQ PUSH 无接收方时会静默丢包，会假装成功）；
  * 结束（含异常）连发 40 帧零速度；
  * **不启动、不杀掉 lekiwi_host**——systemd 的 lekiwi-host.service 已经是 PID 1 管的，
    再起一个会抢舵机串口，杀掉又会被 Restart=always 拉起来。这里只当客户端。

用法（在 Pi 上，先确认 host 在跑）：

    .venv/bin/python _nudge_axis.py --axis x --sign 1            # 预览
    .venv/bin/python _nudge_axis.py --axis x --sign 1 --go       # 真发

体力活请配合 locks/robot.lock + 人类当次许可。
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from urllib.parse import urlparse

DEFAULT_ADDR = "tcp://127.0.0.1:5555"

# 硬上限：标定只允许小幅动作。想更大就改代码并说明原因，不要用参数绕过。
MAX_LINEAR_MPS = 0.06
MAX_YAW_DPS = 10.0
MAX_DURATION_S = 1.0
SEND_INTERVAL_S = 0.05
ZERO_FRAMES = 40


def _host_listening(addr: str) -> bool:
    parsed = urlparse(addr)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 5555
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def _build(axis: str, value: float) -> str:
    payload = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
    payload[f"{axis}.vel"] = value
    return json.dumps(payload)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="单次带硬上限的底盘点动（标定用）")
    ap.add_argument("--axis", choices=("x", "y", "theta"), required=True)
    ap.add_argument("--sign", type=int, choices=(1, -1), required=True)
    ap.add_argument(
        "--speed",
        type=float,
        default=None,
        help=f"x/y 单位 m/s（上限 {MAX_LINEAR_MPS}）；theta 单位 deg/s（上限 {MAX_YAW_DPS}）",
    )
    ap.add_argument("--dur", type=float, default=0.5, help=f"秒，上限 {MAX_DURATION_S}")
    ap.add_argument("--addr", default=DEFAULT_ADDR, help="lekiwi_host ZMQ 地址")
    ap.add_argument("--go", action="store_true", help="真的发送；不加则只打印预览")
    args = ap.parse_args(argv)

    speed = args.speed
    if speed is None:
        speed = 0.03 if args.axis in ("x", "y") else 5.0
    if speed <= 0:
        print("ERROR: --speed 必须为正", file=sys.stderr)
        return 2
    limit = MAX_LINEAR_MPS if args.axis in ("x", "y") else MAX_YAW_DPS
    if speed > limit + 1e-9:
        print(f"ERROR: --speed {speed} 超过本脚本硬上限 {limit}，拒绝", file=sys.stderr)
        return 2
    if not (0 < args.dur <= MAX_DURATION_S + 1e-9):
        print(f"ERROR: --dur 必须在 (0, {MAX_DURATION_S}] 内", file=sys.stderr)
        return 2

    value = args.sign * speed
    frames = max(1, int(round(args.dur / SEND_INTERVAL_S)))
    print(
        f"axis={args.axis} value={value:+.3f} "
        f"({'m/s' if args.axis != 'theta' else 'deg/s'}) "
        f"dur={args.dur}s frames={frames} addr={args.addr}"
    )
    print(f"payload: {_build(args.axis, value)}")

    if not args.go:
        print("dry-run：未发送。确认方向和架空状态后加 --go 才真发。")
        return 0

    if not _host_listening(args.addr):
        print(
            f"ERROR: {args.addr} 没人监听。lekiwi_host 没起来（先查底盘舵机上电）。\n"
            "ZMQ PUSH 对无接收方的发送会静默丢包，所以这里直接拒绝，避免假成功。",
            file=sys.stderr,
        )
        return 3

    import zmq  # 只在真要发的时候才 import

    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUSH)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(args.addr)
    time.sleep(0.15)  # 给 PULL 侧建链

    move = _build(args.axis, value)
    stop = _build("x", 0.0)  # x 置 0 后其余已为 0
    sent = stop_sent = 0
    try:
        for _ in range(frames):
            sock.send_string(move)
            sent += 1
            time.sleep(SEND_INTERVAL_S)
    finally:
        for _ in range(ZERO_FRAMES):
            try:
                sock.send_string(stop)
                stop_sent += 1
            except Exception:
                pass
            time.sleep(SEND_INTERVAL_S)
        sock.close(0)
        ctx.term()

    print(json.dumps({"ok": stop_sent == ZERO_FRAMES, "axis": args.axis,
                      "value": value, "sent": sent, "stop_sent": stop_sent},
                     ensure_ascii=False))
    return 0 if stop_sent == ZERO_FRAMES else 1


if __name__ == "__main__":
    raise SystemExit(main())
