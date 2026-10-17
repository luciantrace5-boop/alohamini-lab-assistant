#!/usr/bin/env python3
"""底盘沿机体系 +X 前进/后退：通过 ZMQ 给 lekiwi_host 发 x.vel（不碰手臂）。

约定与 lekiwi 一致：x.vel 单位 m/s；正值为机体系前方。
开环按时长积分，期间持续喂狗防止 host watchdog 停底盘。

硬性：默认动之前拉起 lekiwi，动完（含刷停）立刻关掉，勿长期占臂总线。
紧急停轮等场景可设 CHASSIS_MANAGE_LEKIWI=0 或 manage_lekiwi=False。
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any


DEFAULT_ZMQ = os.environ.get("LEKIWI_ZMQ_ADDR", "tcp://127.0.0.1:5555")


def _assert_lekiwi_listening(zmq_addr: str) -> None:
    """ZMQ PUSH 连不上接收方时默认静默丢包；用端口探测避免假成功。"""
    import socket
    from urllib.parse import urlparse

    parsed = urlparse(zmq_addr)
    host = parsed.hostname or "127.0.0.1"
    port = int(parsed.port or 5555)
    try:
        with socket.create_connection((host, port), timeout=0.8):
            return
    except OSError as exc:
        raise RuntimeError(
            f"lekiwi_host 未监听 {zmq_addr}（{exc}）。"
            "先 bash scripts/_pi_start_lekiwi.sh；动臂前的 pkill 会杀掉它。"
        ) from exc


def _manage_lekiwi_enabled(flag: bool | None) -> bool:
    if flag is not None:
        return bool(flag)
    return os.environ.get("CHASSIS_MANAGE_LEKIWI", "1").strip().lower() not in {
        "0",
        "off",
        "false",
        "no",
    }


def _lekiwi_listening(zmq_addr: str) -> bool:
    try:
        _assert_lekiwi_listening(zmq_addr)
        return True
    except RuntimeError:
        return False


def _start_lekiwi(zmq_addr: str = DEFAULT_ZMQ) -> None:
    if _lekiwi_listening(zmq_addr):
        print("底盘前：lekiwi_host 已在听", flush=True)
        return
    script = Path(__file__).resolve().parent / "scripts" / "_pi_start_lekiwi.sh"
    if not script.is_file():
        raise RuntimeError(f"未找到 {script}")
    print("底盘前：启动 lekiwi_host", flush=True)
    subprocess.run(["bash", str(script)], check=False)
    time.sleep(0.5)


def _stop_lekiwi() -> None:
    print("底盘后：关闭 lekiwi_host，释放总线", flush=True)
    subprocess.run(
        ["pkill", "-f", "lerobot.robots.alohamini.lekiwi_host"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.5)


def chassis_forward(
    delta_m: float,
    *,
    x_vel_mps: float | None = None,
    settle_s: float = 0.45,
    zmq_addr: str = DEFAULT_ZMQ,
    manage_lekiwi: bool | None = None,
) -> dict[str, Any]:
    """按开环时长沿 +X 走约 delta_m（负值后退）。"""
    if abs(delta_m) < 0.005:
        return {"ok": True, "delta_m": 0.0, "skipped": True}

    vel = float(x_vel_mps if x_vel_mps is not None else os.environ.get("CHASSIS_X_VEL", "0.08"))
    if vel <= 0:
        raise ValueError("x_vel_mps 必须为正")

    max_step = float(os.environ.get("CHASSIS_MAX_FORWARD_M", "0.25"))
    if abs(delta_m) > max_step + 1e-9:
        raise RuntimeError(f"单次前进 {delta_m:.3f}m 超过上限 {max_step:.3f}m，拒绝发送")

    import zmq

    do_manage = _manage_lekiwi_enabled(manage_lekiwi)
    if do_manage:
        _start_lekiwi(zmq_addr)
    try:
        # PUSH 无接收方时仍会“发送成功”；先确认 5555 有人在听，避免空转报 ok。
        _assert_lekiwi_listening(zmq_addr)

        sign = 1.0 if delta_m > 0 else -1.0
        duration = abs(delta_m) / vel
        ctx = zmq.Context()
        sock = ctx.socket(zmq.PUSH)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(zmq_addr)
        # 给 PULL 侧一点建链时间
        time.sleep(0.15)
        payload_move = {"x.vel": sign * vel, "y.vel": 0.0, "theta.vel": 0.0}
        payload_stop = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
        stop_json = json.dumps(payload_stop)
        t0 = time.perf_counter()
        sent = 0
        stopped = 0
        try:
            while time.perf_counter() - t0 < duration:
                sock.send_string(json.dumps(payload_move))
                sent += 1
                time.sleep(0.05)
        finally:
            # 无论正常结束还是异常，都必须连发零速度；host 崩了也尽量刷停。
            try:
                for _ in range(30):
                    sock.send_string(stop_json)
                    stopped += 1
                    time.sleep(0.05)
            except Exception as exc:
                print(f"chassis_forward 停轮发送异常：{exc}", flush=True)
            try:
                sock.close(0)
            except Exception:
                pass
            try:
                ctx.term()
            except Exception:
                pass
            time.sleep(max(0.0, settle_s))
        return {
            "ok": True,
            "delta_m": float(delta_m),
            "x_vel_mps": vel,
            "duration_s": duration,
            "zmq_addr": zmq_addr,
            "sent": sent,
            "stop_sent": stopped,
            "managed_lekiwi": do_manage,
        }
    finally:
        if do_manage:
            _stop_lekiwi()
