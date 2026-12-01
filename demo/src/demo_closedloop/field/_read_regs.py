#!/usr/bin/env python3
"""只读：检查底盘三个轮舵机的关键寄存器（扭矩/工作模式/速度）。

只读，不写任何寄存器。为了和正在运行的 lekiwi_host 抢串口，带重试。

用法（Pi 上）：
    .venv/bin/python _read_regs.py [--port /dev/am_arm_follower_left] [--ids 8,9,10]
"""
from __future__ import annotations

import argparse
import sys

try:
    from scservo_sdk import COMM_SUCCESS, PacketHandler, PortHandler
except ImportError:  # pragma: no cover
    sys.exit("缺 scservo_sdk：用 /home/netsama/lerobot_alohamini_lite/.venv/bin/python 运行")

REGS = (
    ("Operating_Mode", 33, 1),
    ("Torque_Enable", 40, 1),
    ("Lock", 55, 1),
    ("Goal_Velocity", 46, 2),
    ("Present_Position", 56, 2),
    ("Present_Velocity", 58, 2),
)
RETRIES = 6


def read_with_retry(pk, ph, mid: int, addr: int, size: int):
    for _ in range(RETRIES):
        raw_v = []
        ok = True
        for i in range(size):
            val, comm, err = pk.read1ByteTxRx(ph, mid, addr + i)
            if not (comm == COMM_SUCCESS and err == 0):
                ok = False
                break
            raw_v.append(val)
        if ok:
            # little-endian 16-bit for size==2
            if size == 2:
                return raw_v[0] | (raw_v[1] << 8)
            return raw_v[0]
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/am_arm_follower_left")
    ap.add_argument("--ids", default="8,9,10")
    args = ap.parse_args(argv)
    ids = [int(x) for x in args.ids.split(",")]

    ph = PortHandler(args.port)
    if not ph.openPort():
        print(f"openPort 失败: {args.port}")
        return 2
    ph.setBaudRate(1_000_000)
    pk = PacketHandler(0)

    for mid in ids:
        model, comm, err = pk.ping(ph, mid)
        if not (comm == COMM_SUCCESS and err == 0):
            print(f"id={mid}: 不应答")
            continue
        print(f"id={mid} (model={model}):")
        for name, addr, size in REGS:
            v = read_with_retry(pk, ph, mid, addr, size)
            if v is None:
                print(f"  {name:16s} = <读取失败>")
            elif name == "Present_Velocity":
                # STS: 有符号，单位 0.1 rad/s 级（原始 ticks）
                sv = v - 65536 if v >= 32768 else v
                print(f"  {name:16s} = {sv}")
            else:
                print(f"  {name:16s} = {v}")

    ph.closePort()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
