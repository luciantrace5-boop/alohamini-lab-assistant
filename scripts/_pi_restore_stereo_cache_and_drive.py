#!/usr/bin/env python3
"""恢复双目锁定时的 target 点（撤销假前进缓存），拉起 lekiwi，再前进。"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from approach_touch import execute_plan, plan_approach_touch  # noqa: E402
from target_range import save_latest  # noqa: E402

# 18:40 锁定成功时的点（假前进前）
STEREO_LOCK = {
    "method": "stereo_pair_lock",
    "quality": "ok",
    "stereo_landmark": "绿色POWER翘板靠近ON可按区",
    "wrist_depth_m": 0.317,
    "wrist_distance_m": 0.319,
    "ray_residual_m": 0.012112840589190254,
    "lift_uv": [268.5, 254.0],
    "wrist_uv": [301.0, 254.0],
    # approach_report 锁定瞬间 target（未扣底盘）
    "target_id1_m": [0.5734799254072815, -0.08494213964050337, 0.08518954287840148],
    "q_deg": [
        1.9340659379959106,
        107.07691955566406,
        -47.82417678833008,
        -85.62637329101562,
        -2.373626470565796,
        10.725275039672852,
        -21.27472496032715,
    ],
    "updated_at": time.time(),
}


def _wait_port(host: str = "127.0.0.1", port: int = 5555, timeout_s: float = 20.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.4)
    return False


def main() -> int:
    print("恢复 stereo 锁定点到缓存…", flush=True)
    save_latest(STEREO_LOCK)
    print("拉起 lekiwi_host…", flush=True)
    subprocess.run(
        ["bash", str(ROOT / "scripts" / "_pi_start_lekiwi.sh")],
        cwd=str(ROOT),
        check=False,
    )
    if not _wait_port():
        print("ERROR: 5555 未就绪", flush=True)
        return 2
    print("5555 已监听", flush=True)
    import numpy as np

    q = np.asarray(STEREO_LOCK["q_deg"], float)
    target = STEREO_LOCK["target_id1_m"]
    plan = plan_approach_touch(
        q,
        target,
        chassis_extra_m=0.02,
        range_meta={"method": "stereo_pair_lock", "source": "restored_lock"},
    )
    print(
        json.dumps(
            {
                "reason": plan.get("reason"),
                "claw_ahead_m": (plan.get("current") or {}).get("claw_ahead_m"),
                "chassis_delta_m": (plan.get("chassis") or {}).get("delta_m"),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    os.environ["APPROACH_TOUCH_CONFIRM"] = "DRIVE_FORWARD"
    os.environ["CHASSIS_STEREO_CHECK"] = "0"
    # 前进前再确认端口
    if not _wait_port(timeout_s=3):
        print("ERROR: 前进前 5555 又没了", flush=True)
        return 3
    out = execute_plan(plan, execute=True)
    print(json.dumps({"ok": out.get("ok"), "chassis_result": out.get("chassis_result")}, ensure_ascii=False), flush=True)
    return 0 if out.get("ok") and (out.get("chassis_result") or {}).get("ok") else 4


if __name__ == "__main__":
    raise SystemExit(main())
