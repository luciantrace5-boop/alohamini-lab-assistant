#!/usr/bin/env python3
"""只读：探测两条总线上的舵机应答，并读它们回传的供电电压。

不写任何舵机寄存器、不使能扭矩、不旋转。只有 ping（读）和读 Present_Voltage。

在 Pi 上用 venv 跑（需要 scservo_sdk）：

    /home/netsama/lerobot_alohamini_lite/.venv/bin/python _probe_bus.py

期望（2026-11-29 已核实的物理接线）：
    /dev/am_arm_follower_left  = 底盘轮 8/9/10（+ 左臂 1-7，若左臂接上）
    /dev/am_arm_follower_right = 右臂 1-7 + 升降 11

读到的电压直接回答"那块 WaveShare 板到底供了多少伏"——比万用表快。
"""
from __future__ import annotations

import sys

try:
    from scservo_sdk import COMM_SUCCESS, PacketHandler, PortHandler
except ImportError:  # pragma: no cover
    sys.exit(
        "缺 scservo_sdk：请用 /home/netsama/lerobot_alohamini_lite/.venv/bin/python 运行本脚本"
    )

PORTS = ("/dev/am_arm_follower_left", "/dev/am_arm_follower_right")
BAUD = 1_000_000
ID_RANGE = range(1, 21)
ADDR_PRESENT_VOLTAGE = 62  # 1 字节，单位 0.1 V


def probe_port(port: str) -> list[tuple[int, int]]:
    ph = PortHandler(port)
    if not ph.openPort():
        print(f"{port}: 打不开（设备不存在 / 被 lekiwi-host 独占 / 权限不足）")
        return []
    ph.setBaudRate(BAUD)
    pk = PacketHandler(0)

    alive: list[tuple[int, int]] = []
    for mid in ID_RANGE:
        try:
            model, comm, err = pk.ping(ph, mid)
        except Exception:
            continue
        if comm == COMM_SUCCESS and model not in (0, 255) and err == 0:
            alive.append((mid, model))

    print(f"{port}: 应答 {len(alive)} 个 -> {alive}")

    for mid, _model in alive:
        try:
            raw, comm, err = pk.read1ByteTxRx(ph, mid, ADDR_PRESENT_VOLTAGE)
        except Exception as exc:  # pragma: no cover
            print(f"  id={mid}: 读电压异常 {exc}")
            continue
        if comm == COMM_SUCCESS and err == 0:
            print(f"  id={mid}: 供电 {raw / 10.0:.1f} V")
        else:
            print(f"  id={mid}: 电压读回失败 comm={comm} err={err}")

    ph.closePort()
    return alive


def main() -> int:
    print("=== 只读探测（不动作、不写寄存器）===")
    results = {port: probe_port(port) for port in PORTS}

    left_ids = {mid for mid, _ in results.get(PORTS[0], [])}
    base_ok = {8, 9, 10} <= left_ids
    print()
    print(f"结论: 底盘轮 8/9/10 全部应答 = {base_ok}")
    if not base_ok:
        print("  -> 底盘轮不上电/总线没通，先修供电再谈任何运动")
    return 0 if base_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
