#!/usr/bin/env python3
"""纯调度规划测试：只问模型如何拆 skill，不抓相机、不发舵机。

用法（主机上）：
  source ~/.config/alohamini/vision.env
  PYTHONPATH=.:src .venv/bin/python scripts/test_skill_plan.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lab.verbs import normalize_verb  # noqa: E402
from lab_qa_agent import SYSTEM_PROMPT, _chat  # noqa: E402

ALLOWED = {"look", "detect", "show", "point", "search", "act", "done"}
LIVE_META = {
    "ok": True,
    "views": ["lift", "wrist"],
    "note": "本测试未附真实照片，仅文字 meta；按已有实时画面规则决策。",
    "lift": {"brightness": 92.0, "too_dark": False},
    "wrist": {"brightness": 81.0, "too_dark": False},
}

CASES: list[dict[str, Any]] = [
    {
        "id": "press_switch",
        "text": "帮我打开光纤光源开关",
        "expect_verb": "press",
        "need_act": True,
        "forbid_search": True,
    },
    {
        "id": "flip_lever",
        "text": "把那个拨杆拨一下",
        "expect_verb": "flip",
        "need_act": True,
        "forbid_search": True,
    },
    {
        "id": "twist_knob",
        "text": "把电压粗调旋钮拧一下",
        "expect_verb": "twist",
        "need_act": True,
        "forbid_search": True,
    },
    {
        "id": "push_slider",
        "text": "往前推一下那个滑块",
        "expect_verb": "push",
        "need_act": True,
        "forbid_search": True,
    },
    {
        "id": "where_power",
        "text": "画面里电源在哪",
        "expect_verb": None,
        "need_act": False,
        "forbid_search": True,
        "expect_names": {"detect", "point", "done"},
    },
    {
        "id": "find_photoelectric",
        "text": "帮我找一下光电效应实验仪",
        "expect_verb": None,
        "need_act": False,
        "forbid_search": False,
        "allow_search": True,
    },
    {
        "id": "no_robot",
        "text": "2加2等于几",
        "expect_verb": None,
        "need_act": False,
        "forbid_search": True,
        "no_motion": True,
    },
]


def _header(user_text: str) -> str:
    return (
        "[实时画面] 本轮决策前已自动抓取升降台与腕部最新帧（非 skill 回传，不必 look/show）。\n"
        f"meta={json.dumps(LIVE_META, ensure_ascii=False)}\n\n"
        f"{user_text}"
    )


def _skill_names(envelope: dict[str, Any]) -> list[str]:
    skills = envelope.get("skills") or []
    names = []
    for item in skills:
        if isinstance(item, dict):
            names.append(str(item.get("name") or "").strip())
    return names


def _fake_results(skills: list[dict[str, Any]]) -> list[dict[str, Any]]:
    observations = []
    for skill in skills:
        if not isinstance(skill, dict):
            continue
        name = str(skill.get("name") or "")
        if name == "detect":
            objects = skill.get("objects") or ["目标"]
            if isinstance(objects, str):
                objects = [objects]
            results = []
            for obj in objects:
                results.append(
                    {
                        "name": str(obj),
                        "found": True,
                        "bbox_px": [120, 90, 220, 190],
                        "confidence": 0.88,
                    }
                )
            observations.append(
                {
                    "skill": skill,
                    "result": {
                        "ok": True,
                        "skill": "detect",
                        "camera": skill.get("camera") or "lift",
                        "results": results,
                    },
                }
            )
        elif name == "point":
            target = str(skill.get("target") or "")
            stage = "observe_parent"
            if any(k in target for k in ("旋钮", "开关", "按键", "滑块", "拨杆", "COARSE")):
                stage = "align_part"
            observations.append(
                {
                    "skill": skill,
                    "result": {
                        "ok": True,
                        "skill": "point",
                        "stage": stage,
                        "target": target,
                        "executed": False,
                        "note": "规划测试：未发舵机。观察位/对准视为已完成。",
                    },
                }
            )
        elif name == "act":
            observations.append(
                {
                    "skill": skill,
                    "result": {
                        "ok": True,
                        "skill": "act",
                        "verb": skill.get("verb"),
                        "target": skill.get("target"),
                        "dry_run": True,
                        "note": "规划测试：未接触。",
                    },
                }
            )
        elif name == "search":
            observations.append(
                {
                    "skill": skill,
                    "result": {
                        "ok": True,
                        "skill": "search",
                        "found": True,
                        "target": skill.get("target"),
                        "note": "规划测试：假定当前朝向已看到目标。",
                    },
                }
            )
        elif name == "done":
            observations.append({"skill": skill, "result": {"ok": True, "skill": "done"}})
        else:
            observations.append(
                {
                    "skill": skill,
                    "result": {"ok": False, "skill": name, "error": "规划测试未模拟此技能"},
                }
            )
    return observations


def run_case(case: dict[str, Any], max_turns: int = 4) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    pending = f"用户原话：{case['text']}"
    turns: list[dict[str, Any]] = []
    invented: list[str] = []
    verbs_seen: list[str] = []
    names_all: list[str] = []
    used_look = False

    for turn in range(1, max_turns + 1):
        messages.append({"role": "user", "content": _header(pending)})
        envelope = _chat(messages)
        skills = envelope.get("skills") or []
        if not isinstance(skills, list):
            skills = []
        names = _skill_names(envelope)
        names_all.extend(names)
        if "look" in names or "show" in names:
            used_look = True
        for item in skills:
            if not isinstance(item, dict):
                continue
            n = str(item.get("name") or "")
            if n and n not in ALLOWED:
                invented.append(n)
            if n == "act":
                raw = str(item.get("verb") or item.get("action") or "")
                verbs_seen.append(normalize_verb(raw) or raw)
        turns.append({"turn": turn, "envelope": envelope})
        messages.append({"role": "assistant", "content": json.dumps(envelope, ensure_ascii=False)})
        if not skills or "done" in names:
            break
        pending = (
            "技能回传（纯 JSON，照片不在这条里——下一轮决策前会再自动附带最新实时画面）。\n"
            "若 point.stage=observe_parent 已完成：下一轮看腕部近景后直接 point 具体部件，不要 show。\n"
            + json.dumps(_fake_results([s for s in skills if isinstance(s, dict)]), ensure_ascii=False)
        )

    problems: list[str] = []
    if invented:
        problems.append(f"发明了未知 skill: {invented}")
    if case.get("forbid_search") and "search" in names_all:
        problems.append("不该 search 却调用了 search")
    if case.get("need_act"):
        expect = case.get("expect_verb")
        if expect not in verbs_seen:
            problems.append(f"未发出 act({expect})，实际动词={verbs_seen or '无'}")
    if case.get("no_motion"):
        motion = [n for n in names_all if n in {"point", "search", "act"}]
        if motion:
            problems.append(f"算术题不应动机器人，却调用了 {motion}")
    if used_look:
        problems.append("已有实时画面仍调用了 look/show")

    return {
        "id": case["id"],
        "text": case["text"],
        "ok": not problems,
        "problems": problems,
        "skill_trace": names_all,
        "verbs": verbs_seen,
        "turns": turns,
    }


def main() -> int:
    if not os.environ.get("VISION_API_URL") or not os.environ.get("VISION_API_KEY"):
        print("请先 source ~/.config/alohamini/vision.env", file=sys.stderr)
        return 2
    reports = []
    failed = 0
    for case in CASES:
        print(f"\n===== {case['id']}: {case['text']} =====", flush=True)
        try:
            report = run_case(case)
        except Exception as exc:
            report = {
                "id": case["id"],
                "text": case["text"],
                "ok": False,
                "problems": [f"调度异常: {exc}"],
                "skill_trace": [],
                "verbs": [],
                "turns": [],
            }
        reports.append(report)
        status = "PASS" if report["ok"] else "FAIL"
        if not report["ok"]:
            failed += 1
        print(f"{status} skills={report.get('skill_trace')} verbs={report.get('verbs')}")
        if report["problems"]:
            print("  " + "；".join(report["problems"]))
        for turn in report.get("turns") or []:
            env = turn["envelope"]
            print(
                f"  第{turn['turn']}轮 say={env.get('say')!r} "
                f"skills={json.dumps(env.get('skills'), ensure_ascii=False)}"
            )
    summary = {"failed": failed, "total": len(CASES), "reports": reports}
    out = Path("/tmp/lab_skill_plan_test.json")
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n汇总 {len(CASES) - failed}/{len(CASES)} 通过  → {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
