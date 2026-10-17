#!/usr/bin/env python3
"""带场景文字提示的规划复查（仍不抓图、不发舵机）。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import test_skill_plan as t  # noqa: E402

HINTS = {
    "press_switch": "升降台画面里能清楚看到光纤光源整机和面板上的电源开关。",
    "flip_lever": "腕部近景里是一个船型拨杆，不是旋钮。",
    "push_slider": "画面中央是一个可前后推动的滑块，不在电源面板上。",
}


def main() -> int:
    if not os.environ.get("VISION_API_URL"):
        print("请先 source ~/.config/alohamini/vision.env", file=sys.stderr)
        return 2
    failed = 0
    for case in t.CASES:
        if case["id"] not in HINTS:
            continue
        hinted = dict(case)
        hinted["text"] = case["text"] + "（" + HINTS[case["id"]] + "）"
        print(f"\n===== {case['id']} hinted =====", flush=True)
        report = t.run_case(hinted)
        status = "PASS" if report["ok"] else "FAIL"
        if not report["ok"]:
            failed += 1
        print(f"{status} skills={report['skill_trace']} verbs={report['verbs']}")
        if report["problems"]:
            print("  " + "；".join(report["problems"]))
        for turn in report["turns"]:
            env = turn["envelope"]
            print(
                f"  第{turn['turn']}轮 say={env.get('say')!r} "
                f"skills={json.dumps(env.get('skills'), ensure_ascii=False)}"
            )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
