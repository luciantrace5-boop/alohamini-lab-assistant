#!/usr/bin/env python3
"""在树莓派上把调度 VL 换成更强的读图模型。"""
from pathlib import Path

MODEL = "Qwen/Qwen2.5-VL-72B-Instruct"
p = Path.home() / ".config/alohamini/vision.env"
text = p.read_text(encoding="utf-8") if p.exists() else ""
lines = text.splitlines()
out: list[str] = []
seen = False
for line in lines:
    if line.startswith("export LAB_QA_SCHEDULER_MODEL=") or line.startswith(
        "export VISION_SCHEDULER_MODEL="
    ):
        if not seen:
            out.append(f"export LAB_QA_SCHEDULER_MODEL={MODEL}")
            seen = True
        continue
    out.append(line)
if not seen:
    out.append(f"export LAB_QA_SCHEDULER_MODEL={MODEL}")
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"updated LAB_QA_SCHEDULER_MODEL={MODEL}")
for line in p.read_text(encoding="utf-8").splitlines():
    if "MODEL" in line:
        print(line)
