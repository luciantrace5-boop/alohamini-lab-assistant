#!/usr/bin/env python3
"""
assistant_llm_adapter.py

简单的 LLM 适配器：若设置了环境变量 `LLM_API_URL` 和 `LLM_API_KEY`，会把用户文本以 JSON POST 转发到该接口并期望返回 JSON 格式的动作：{"actions": [...]}
若未配置或远端调用失败，则使用一个非常简单的规则解析器，仅支持诸如"前进1s然后停止"之类的基本命令。

注意：不要在聊天中粘贴你的 API key。把密钥设置为环境变量 `LLM_API_KEY`。
"""
import json
import os
import re
from typing import Any, Dict

import requests


SYSTEM_PROMPT_BASE = """你是一个机器人控制助手。用户会用自然语言描述动作，你需要解析成结构化的动作序列。

当前支持的机器人类型：轮式移动底盘 + 升降台 + 双臂关节。

可用动作类型：
1. base_move - 底盘移动，参数：x_vel(前进速度m/s), y_vel(左右速度m/s), theta_vel(旋转速度deg/s), duration(持续时间秒)
2. stop - 停止底盘
3. lift - 升降台，参数：height_mm(高度毫米)
4. joint - 关节控制，参数：joint(关节名), pos(位置-180~180度)。支持简写：a1-a7(左臂), b1-b7(右臂)
5. script_ref - 引用已保存脚本，参数：script_name(脚本名)

对于"前进1s然后停止"这样的指令，必须返回以下格式的JSON：
{"actions": [{"type": "base_move", "x_vel": 0.12, "y_vel": 0.0, "theta_vel": 0.0, "duration": 1.0}, {"type": "stop"}]}

重要规则：
- 前进速度建议 0.12 m/s，后退 -0.12 m/s
- 每个移动动作后如果需要自动停止，加duration参数
- 必须只返回JSON对象，不要markdown代码块，不要其他解释文字
- 只返回：{"actions": [...]} 这种格式
- 关节简写：a1=左肩旋转, a2=左肩抬起, a3=左肘弯曲, a4=左腕弯曲, a5=左腕旋转, a6=左腕滚动, a7=左夹爪, b1-b7对应右臂
- 如果用户要求执行一个简单动作（如"前进"、"左转"），请直接生成对应动作
- 如果用户要求执行一个复杂动作（如"挥左手"、"鼓掌"），并且系统中有匹配的已保存脚本，请优先使用 script_ref 引用该脚本，不要自己重新生成joint序列
- 只有当用户要求执行一个复杂动作，且没有对应的已保存脚本时，才自己生成joint动作序列"""


JOINT_SHORT_MAP = {
    "a1": "arm_left_shoulder_pan", "a2": "arm_left_shoulder_lift",
    "a3": "arm_left_elbow_flex", "a4": "arm_left_wrist_flex",
    "a5": "arm_left_wrist_yaw", "a6": "arm_left_wrist_roll",
    "a7": "arm_left_gripper",
    "b1": "arm_right_shoulder_pan", "b2": "arm_right_shoulder_lift",
    "b3": "arm_right_elbow_flex", "b4": "arm_right_wrist_flex",
    "b5": "arm_right_wrist_yaw", "b6": "arm_right_wrist_roll",
    "b7": "arm_right_gripper",
}


def _get_script_store() -> Dict[str, str]:
    """读取已保存的脚本列表"""
    from pathlib import Path
    store_path = Path.home() / ".cache" / "lerobot" / "alohamini_gui_scripts.json"
    if not store_path.exists():
        return {}
    try:
        with store_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def call_remote_llm(text: str) -> Dict[str, Any]:
    url = os.environ.get('LLM_API_URL')
    key = os.environ.get('LLM_API_KEY')
    # 允许GUI通过环境变量覆盖模型
    model = os.environ.get('LLM_MODEL') or 'Pro/moonshotai/Kimi-K2.6'
    if not url or not key:
        raise RuntimeError('LLM_API_URL or LLM_API_KEY not configured')

    # 动态构建 system prompt，注入已保存脚本列表（使用字符串拼接避免格式冲突）
    store = _get_script_store()
    if store:
        scripts_list = "\n".join([f"- {name}" for name in sorted(store.keys())])
    else:
        scripts_list = "（暂无已保存脚本）"
    system_prompt = SYSTEM_PROMPT_BASE + f"\n\n当前系统中已保存的脚本列表：\n{scripts_list}\n\n请严格返回 {{\"actions\": [...]}} 格式的 JSON，不要添加 markdown 代码块标记或其他解释文字。"

    headers = {
        'Authorization': f'Bearer {key}',
        'Content-Type': 'application/json',
    }
    # SiliconFlow / OpenAI compatible format
    payload = {
        'model': model,
        'messages': [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': text}
        ],
        'temperature': 0.1,
        'max_tokens': 512,
        'stream': False  # 可以改成True启用流式，但GUI需要相应调整
    }
    # Handle URL with or without /v1 suffix
    chat_url = url.rstrip('/')
    if not chat_url.endswith(('/chat/completions', '/v1')):
        chat_url = chat_url + '/chat/completions'
    elif chat_url.endswith('/v1'):
        chat_url = chat_url + '/chat/completions'
    resp = requests.post(chat_url, headers=headers, json=payload, timeout=(5, 15))
    resp.raise_for_status()
    result = resp.json()

    # Parse OpenAI format response
    if 'choices' in result and len(result['choices']) > 0:
        content = result['choices'][0]['message']['content']
        # Try to extract JSON from content
        try:
            # Look for JSON in the content
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                return json.loads(content)
        except json.JSONDecodeError:
            raise RuntimeError(f'LLM returned non-JSON content: {content[:200]}')
    else:
        raise RuntimeError(f'Unexpected API response format: {result}')


def rule_based_parse(text: str) -> Dict[str, Any]:
    """简单的规则解析器，支持底盘、升降台、关节控制"""
    t = text.strip()
    actions = []

    # 检查是否请求运行某个脚本（显式提到"运行/执行XX脚本"）
    m = re.search(r'(?:运行|执行)["\']?(\w+)["\']?(?:脚本)?', t)
    if m:
        script_name = m.group(1)
        store = _get_script_store()
        if script_name in store:
            return {"actions": [{"type": "script_ref", "script_name": script_name}]}

    # 检查是否匹配已保存脚本的名称（用户直接说脚本名，如"鼓掌"、"挥左手"）
    store = _get_script_store()
    for script_name in store.keys():
        if script_name in t:
            return {"actions": [{"type": "script_ref", "script_name": script_name}]}

    # 前进|向前 Xs
    m = re.search(r'前进\s*(\d+(?:\.\d+)?)\s*s?', t)
    if m:
        dur = float(m.group(1))
        actions.append({"type": "base_move", "x_vel": 0.12, "y_vel": 0.0, "theta_vel": 0.0, "duration": dur})
        actions.append({"type": "stop"})
        return {"actions": actions}

    # 后退
    m = re.search(r'后退\s*(\d+(?:\.\d+)?)\s*s?', t)
    if m:
        dur = float(m.group(1))
        actions.append({"type": "base_move", "x_vel": -0.12, "y_vel": 0.0, "theta_vel": 0.0, "duration": dur})
        actions.append({"type": "stop"})
        return {"actions": actions}

    # 左转
    m = re.search(r'左转\s*(\d+(?:\.\d+)?)\s*(?:s|秒)?', t)
    if m:
        dur = float(m.group(1)) if m.group(1) else 1.0
        actions.append({"type": "base_move", "x_vel": 0.0, "y_vel": 0.0, "theta_vel": 45.0, "duration": dur})
        actions.append({"type": "stop"})
        return {"actions": actions}

    # 右转
    m = re.search(r'右转\s*(\d+(?:\.\d+)?)\s*(?:s|秒)?', t)
    if m:
        dur = float(m.group(1)) if m.group(1) else 1.0
        actions.append({"type": "base_move", "x_vel": 0.0, "y_vel": 0.0, "theta_vel": -45.0, "duration": dur})
        actions.append({"type": "stop"})
        return {"actions": actions}

    # 停止
    if '停止' in t or '停' in t:
        return {"actions": [{"type": "stop"}]}

    # 抬升到 N mm
    m = re.search(r'(抬升|升起|升高)到\s*(\d+(?:\.\d+)?)\s*mm', t)
    if m:
        h = float(m.group(2))
        return {"actions": [{"type": "lift", "height_mm": h}]}

    # 关节控制：a1=30 或 arm_left_shoulder_pan=30
    joint_pattern = r'(a[1-7]|b[1-7]|arm_\w+\.pos)=(-?\d+(?:\.\d+)?)'
    matches = re.findall(joint_pattern, t)
    if matches:
        for match in matches:
            j_name = match[0]
            pos = float(match[1])
            if j_name.startswith(('a', 'b')) and len(j_name) == 2:
                j_name = JOINT_SHORT_MAP.get(j_name, j_name)
            actions.append({"type": "joint", "joint": j_name if j_name.endswith('.pos') else j_name + '.pos', "pos": pos})
        return {"actions": actions}

    # 简单挥左手动作
    if '挥' in t and ('左' in t or '左手' in t):
        return {"actions": [
            {"type": "joint", "joint": "arm_left_shoulder_lift.pos", "pos": 45},
            {"type": "joint", "joint": "arm_left_shoulder_lift.pos", "pos": 0},
        ]}

    # 默认无法解析
    return {"error": "could not parse command"}


def parse_text_to_actions(text: str) -> Dict[str, Any]:
    """主入口：优先调用远端 LLM，否则回退规则解析。远端 LLM 需要按约定返回 JSON {"actions": [...]}"""
    url = os.environ.get('LLM_API_URL')
    key = os.environ.get('LLM_API_KEY')
    if url and key:
        try:
            resp = call_remote_llm(text)
            # expect dict with actions
            if isinstance(resp, dict) and 'actions' in resp:
                return resp
        except Exception as e:
            print('LLM remote call failed, fallback to rules:', e)

    return rule_based_parse(text)


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print('Usage: assistant_llm_adapter.py "你的指令文本"')
        sys.exit(1)
    text = sys.argv[1]
    out = parse_text_to_actions(text)
    print(json.dumps(out, ensure_ascii=False, indent=2))
