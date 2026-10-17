#!/usr/bin/env python3
"""底盘原地偏航：通过 ZMQ 给 lekiwi_host 发 x/y/theta.vel（只读发速度，不碰手臂）。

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


def ensure_lekiwi_host(zmq_addr: str = DEFAULT_ZMQ) -> None:
    """供多步偏航会话使用：会话开始拉起，会话内 chassis_yaw(..., manage_lekiwi=False)。"""
    _start_lekiwi(zmq_addr)


def stop_lekiwi_host() -> None:
    """供多步偏航会话结束时释放总线。"""
    _stop_lekiwi()


def chassis_yaw(
    delta_deg: float,
    *,
    theta_vel_degps: float | None = None,
    settle_s: float = 0.45,
    zmq_addr: str = DEFAULT_ZMQ,
    manage_lekiwi: bool | None = None,
) -> dict[str, Any]:
    """按开环时长转过约 delta_deg，期间持续喂狗防止 host watchdog 停底盘。"""
    if abs(delta_deg) < 0.5:
        return {"ok": True, "delta_deg": 0.0, "skipped": True}
    vel = float(theta_vel_degps or os.environ.get("SEARCH_THETA_VEL", "18"))
    if vel <= 0:
        raise ValueError("theta_vel_degps 必须为正")
    # 安全夹紧：单次命令不得超过测试上限（默认 30°）
    max_step = float(os.environ.get("SEARCH_MAX_STEP_DEG", "30"))
    if abs(delta_deg) > max_step + 1e-6:
        raise RuntimeError(f"单次转向 {delta_deg:.1f}° 超过上限 {max_step:.1f}°，拒绝发送")

    import zmq

    do_manage = _manage_lekiwi_enabled(manage_lekiwi)
    if do_manage:
        _start_lekiwi(zmq_addr)
    try:
        _assert_lekiwi_listening(zmq_addr)

        sign = 1.0 if delta_deg > 0 else -1.0
        duration = abs(delta_deg) / vel
        ctx = zmq.Context()
        sock = ctx.socket(zmq.PUSH)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(zmq_addr)
        time.sleep(0.15)
        payload_move = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": sign * vel}
        stop_json = json.dumps({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
        t0 = time.perf_counter()
        stop_sent = 0
        try:
            while time.perf_counter() - t0 < duration:
                sock.send_string(json.dumps(payload_move))
                time.sleep(0.05)
        finally:
            try:
                for _ in range(30):
                    sock.send_string(stop_json)
                    stop_sent += 1
                    time.sleep(0.05)
            except Exception as exc:
                print(f"chassis_yaw 停轮发送异常：{exc}", flush=True)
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
            "delta_deg": float(delta_deg),
            "theta_vel_degps": vel,
            "duration_s": duration,
            "zmq_addr": zmq_addr,
            "stop_sent": stop_sent,
            "managed_lekiwi": do_manage,
        }
    finally:
        if do_manage:
            _stop_lekiwi()
