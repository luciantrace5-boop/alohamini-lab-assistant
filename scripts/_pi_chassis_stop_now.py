#!/usr/bin/env python3
"""紧急：给 lekiwi 连发零速度，停下底盘。"""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def wait_port(timeout_s: float = 25.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with socket.create_connection(("127.0.0.1", 5555), timeout=0.3):
                return True
        except OSError:
            time.sleep(0.25)
    return False


def main() -> int:
    subprocess.run(
        ["bash", str(ROOT / "scripts" / "_pi_start_lekiwi.sh")],
        cwd=str(ROOT),
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if not wait_port():
        print("ERROR: lekiwi 5555 起不来，无法软停；请急停/断电", flush=True)
        return 2
    import zmq

    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUSH)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect("tcp://127.0.0.1:5555")
    time.sleep(0.2)
    stop = json.dumps({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
    n = 80
    for _ in range(n):
        sock.send_string(stop)
        time.sleep(0.05)
    sock.close(0)
    ctx.term()
    print(f"STOP_SENT {n}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
