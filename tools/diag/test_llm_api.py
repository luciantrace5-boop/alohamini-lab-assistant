#!/usr/bin/env python3
"""测试 LLM API 连接"""
import os
import sys

# 加载环境变量
env_file = os.path.expanduser('~/.bashrc')
if os.path.exists(env_file):
    with open(env_file, 'r') as f:
        for line in f:
            if line.startswith('export '):
                line = line[7:].strip()
                if '=' in line:
                    key, value = line.split('=', 1)
                    # Remove quotes if present
                    if value.startswith('"') and value.endswith('"'):
                        value = value[1:-1]
                    os.environ[key] = value

print("环境变量检查:")
print(f"  LLM_API_URL: {os.environ.get('LLM_API_URL', '未设置')}")
print(f"  LLM_API_KEY: {'已设置' if os.environ.get('LLM_API_KEY') else '未设置'}")
print(f"  LLM_MODEL: {os.environ.get('LLM_MODEL', '未设置')}")
print()

# 测试 LLM 适配器
try:
    sys.path.insert(0, os.path.dirname(__file__))
    from examples.alohamini.assistant_llm_adapter import parse_text_to_actions

    test_text = "前进1s然后停止"
    print(f"测试指令: '{test_text}'")
    print("=" * 50)

    result = parse_text_to_actions(test_text)
    print("\n解析结果:")
    import json
    print(json.dumps(result, ensure_ascii=False, indent=2))

except Exception as e:
    print(f"错误: {e}")
    import traceback
    traceback.print_exc()
