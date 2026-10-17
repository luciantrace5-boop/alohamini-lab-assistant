#!/usr/bin/env python3
"""实验台多轮对话 CLI：看清 AI 的 say / skills，先找后确认再开。

在树莓派上：
  cd ~/lerobot_alohamini_lite
  set -a; . ~/.config/alohamini/vision.env
  [ -f ~/.config/alohamini/knowledge_v2.env ] && . ~/.config/alohamini/knowledge_v2.env
  set +a
  PYTHONPATH=.:src LAB_QA_AUTO_POINT=1 \\
    .venv/bin/python -u scripts/lab_qa_chat.py --execute --scan

本机 PowerShell（交互伪终端）：
  .\\scripts\\lab_qa_chat.ps1
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

# Windows SSH / 旧 locale：尽量用 UTF-8，避免 input() 因 GBK 半截字节崩掉
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
# 默认自动确认 point，避免聊天里卡在 POINT_TARGET
os.environ.setdefault("LAB_QA_AUTO_POINT", "1")

from lab_qa_agent import (  # noqa: E402
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    LIFT_DEVICE,
    WRIST_DEVICE,
    LabChatSession,
    LabQaAgent,
)


BANNER = """
╔══════════════════════════════════════════════════╗
║  AlohaMini 实验台 · AI 多轮对话                  ║
║  输入中文指令；看【AI决策】与「技能」            ║
║  例：帮我找一下光纤光源                          ║
║      → AI 找完会问你下一步                       ║
║  例：帮我把平按开关打开（按按钮中间）            ║
║  命令：/quit 退出  /clear 清空会话（保留位姿）   ║
║  调度卡住：输入 r 回车，重新调度                 ║
╚══════════════════════════════════════════════════╝
""".strip()


def _configure_stdio() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def _read_user_line(prompt: str = "\n你> ") -> str | None:
    """兼容 PowerShell→SSH 中文：按字节读再多编码尝试，避免 UnicodeDecodeError 直接崩。"""
    sys.stdout.write(prompt)
    sys.stdout.flush()
    try:
        raw = sys.stdin.buffer.readline()
    except Exception:
        try:
            line = sys.stdin.readline()
        except UnicodeDecodeError as exc:
            print(f"\n输入编码错误（{exc}）。请改用网页：.\\scripts\\lab_qa_chat.ps1 -Web", flush=True)
            return ""
        return None if line == "" and not sys.stdin.isatty() else line.rstrip("\r\n")
    if raw == b"":
        return None
    for enc in ("utf-8", "gbk", "cp936", "gb18030"):
        try:
            return raw.decode(enc).rstrip("\r\n")
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace").rstrip("\r\n")


def main() -> int:
    _configure_stdio()
    p = argparse.ArgumentParser(description="实验台 AI 多轮对话")
    p.add_argument("--execute", action="store_true", help="允许动臂/底盘")
    p.add_argument("--scan", action="store_true", help="允许 search 转底盘")
    p.add_argument("--lift-device", default=LIFT_DEVICE)
    p.add_argument("--wrist-device", default=WRIST_DEVICE)
    args = p.parse_args()

    agent = LabQaAgent(
        lift_device=args.lift_device,
        wrist_device=args.wrist_device,
        width=CAMERA_WIDTH,
        height=CAMERA_HEIGHT,
        execute_point=args.execute,
        allow_search=args.scan,
    )
    session = LabChatSession(agent)
    print(BANNER)
    print(
        f"模式：execute={args.execute} scan={args.scan} "
        f"AUTO_POINT={os.environ.get('LAB_QA_AUTO_POINT')}",
        flush=True,
    )
    print("提示：PowerShell 中文若仍异常，用 .\\scripts\\lab_qa_chat.ps1 -Web", flush=True)
    while True:
        try:
            line = _read_user_line()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。", flush=True)
            return 0
        if line is None:
            print("\n再见。", flush=True)
            return 0
        line = line.strip()
        if not line:
            continue
        if line in {"/quit", "/exit", "quit", "exit"}:
            return 0
        if line == "/clear":
            session = LabChatSession(agent)
            print(
                f"已清空对话与测距缓存，新 task_id={session.task_id}",
                flush=True,
            )
            continue
        print("—— 调度中（可能动底盘/手臂，请稍候）——", flush=True)
        rec = session.ask(line)
        says = rec.get("spoken") or []
        if says:
            print("\n助手:", flush=True)
            for s in says:
                print(f"  {s}", flush=True)
        else:
            for ev in rec.get("events") or []:
                if ev.get("kind") == "say":
                    print(f"\n助手: {ev.get('text')}", flush=True)
        skills = [
            ev.get("skill", {}).get("name")
            for ev in (rec.get("events") or [])
            if ev.get("kind") == "skill"
        ]
        if skills:
            print("本轮已执行 skills:", " → ".join(str(x) for x in skills), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
