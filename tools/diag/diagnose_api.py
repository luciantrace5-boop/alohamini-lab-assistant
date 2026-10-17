#!/usr/bin/env python3
"""诊断 API 连接问题"""
import os
import requests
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

url = os.environ.get('LLM_API_URL', 'https://api.siliconflow.cn/v1')
key = os.environ.get('LLM_API_KEY')
model = os.environ.get('LLM_MODEL', 'Pro/moonshotai/Kimi-K2.6')

print("=" * 60)
print("SiliconFlow API 诊断")
print("=" * 60)
print(f"\n配置信息:")
print(f"  URL: {url}")
print(f"  Key: {'*' * 10}{key[-4:] if key and len(key) > 4 else '未设置'}")
print(f"  Model: {model}")

# 测试1: 列出可用模型
print(f"\n{'='*60}")
print("测试1: 获取模型列表 (验证 API Key)")
print("=" * 60)
try:
    headers = {'Authorization': f'Bearer {key}'}
    models_url = f"{url.rstrip('/')}/models"
    print(f"请求: GET {models_url}")
    resp = requests.get(models_url, headers=headers, timeout=10)
    print(f"状态码: {resp.status_code}")
    if resp.status_code == 200:
        print("✓ API Key 有效!")
        models = resp.json()
        print(f"\n可用模型数: {len(models.get('data', []))}")
        # 查找Kimi模型
        kimi_models = [m for m in models.get('data', []) if 'kimi' in m.get('id', '').lower()]
        if kimi_models:
            print(f"\nKimi 模型:")
            for m in kimi_models[:5]:
                print(f"  - {m.get('id')}")
    else:
        print(f"✗ 失败: {resp.text[:200]}")
except Exception as e:
    print(f"✗ 错误: {e}")

# 测试2: 尝试聊天完成
print(f"\n{'='*60}")
print("测试2: 聊天完成 API")
print("=" * 60)
try:
    headers = {
        'Authorization': f'Bearer {key}',
        'Content-Type': 'application/json',
    }
    chat_url = f"{url.rstrip('/')}/chat/completions"
    print(f"请求: POST {chat_url}")

    payload = {
        'model': model,
        'messages': [
            {'role': 'system', 'content': '你是一个机器人控制助手。返回JSON格式。'},
            {'role': 'user', 'content': '前进1s然后停止'}
        ],
        'temperature': 0.1,
        'max_tokens': 512
    }
    print(f"请求体: {json.dumps(payload, ensure_ascii=False, indent=2)}")

    resp = requests.post(chat_url, headers=headers, json=payload, timeout=30)
    print(f"\n状态码: {resp.status_code}")
    print(f"响应头: {dict(resp.headers)}")

    if resp.status_code == 200:
        result = resp.json()
        print("\n✓ 成功!")
        print(f"响应: {json.dumps(result, ensure_ascii=False, indent=2)[:500]}")
    else:
        print(f"\n✗ 失败: {resp.text[:500]}")
except Exception as e:
    print(f"✗ 错误: {e}")
    import traceback
    traceback.print_exc()

print(f"\n{'='*60}")
print("诊断完成")
print("=" * 60)
