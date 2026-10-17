#!/usr/bin/env python3
"""把观察工作区计划里的 ID4 夹到 factorial 试验安全中心带内。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from raise_and_wave_left_arm import LeftArmInterface  # noqa: E402
from test_analytic_ibvs import LEFT_ARM_PORT  # noqa: E402


def main() -> int:
    plan_in = ROOT / "gravity_identification" / "_auto_pose_plan_10.json"
    if not plan_in.is_file():
        plan_in = ROOT / "gravity_identification" / "left_observation_workspace_plan.json"
    doc = json.loads(plan_in.read_text(encoding="utf-8"))
    # 只用前 10 个（与短档一致）
    poses_src = list(doc.get("poses") or [])[:10]

    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        lo, hi = [float(x) for x in arm.joint_limits[3]]
    finally:
        try:
            arm.bus.disconnect(disable_torque=False)
        except Exception:
            pass

    # wrist factorial：实测 Goal 可能比计划再偏负几度；留更大边距
    # baseline±2 + max(preload=3,delta=3)=3 → ±5；margin1 + 实测余量4 → 中心 [lo+10, hi-10]
    c_lo, c_hi = lo + 10.0, hi - 10.0
    print(f"ID4 limits=[{lo:.1f},{hi:.1f}] safe_centers=[{c_lo:.1f},{c_hi:.1f}]", flush=True)
    poses = []
    for p in poses_src:
        q4 = float(p["id4_deg"])
        q4n = float(min(max(q4, c_lo), c_hi))
        if abs(q4n - q4) > 0.1:
            print(
                f"  clamp ID4 {q4:.0f}->{q4n:.0f} "
                f"(ID2={p['id2_deg']}, ID3={p['id3_deg']})",
                flush=True,
            )
        poses.append(
            {
                "id2_deg": float(p["id2_deg"]),
                "id3_deg": float(p["id3_deg"]),
                "id4_deg": q4n,
            }
        )
    out_doc = {
        "version": 1,
        "purpose": "id4_safe_subset_for_wrist_factorial",
        "units": "deg",
        "coverage_note": "first 10 poses; ID4 clamped for ±3 baseline and Δ≤4 factorial",
        "poses": poses,
    }
    out = ROOT / "gravity_identification" / "_auto_pose_plan_10_id4safe.json"
    out.write_text(json.dumps(out_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} n={len(poses)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
