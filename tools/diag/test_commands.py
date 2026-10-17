#!/usr/bin/env python3
"""测试各种指令的解析"""
import os
import sys
import json

# 加载环境变量
env_file = os.path.expanduser('~/.bashrc')
if os.path.exists(env_file):
    with open(env_file, 'r') as f:
        for line in f:
            if line.startswith('export '):
                line = line[7:].strip()
                if '=' in line:
                    key, value = line.split('=', 1)
                    if value.startswith('"') and value.endswith('"'):
                        value = value[1:-1]
                    os.environ[key] = value

sys.path.insert(0, os.path.dirname(__file__))
from examples.alohamini.assistant_llm_adapter import parse_text_to_actions

test_commands = [
    "前进1s然后停止",
    "后退2s",
    "停止",
    "抬升到100mm",
    "前进3秒然后停止",
    "左转",
    "右转",
]

print("=" * 70)
print("LLM 指令解析测试")
print("=" * 70)

for cmd in test_commands:
    print(f"\n指令: '{cmd}'")
    print("-" * 50)
    result = parse_text_to_actions(cmd)
    print(json.dumps(result, ensure_ascii=False, indent=2))
