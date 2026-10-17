#!/usr/bin/env python3
"""抓取左臂摄像头一帧并调用硅基流动视觉模型识别画面物体。"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request

import cv2


API_URL = "https://api.siliconflow.cn/v1/chat/completions"
DEFAULT_MODEL = "Qwen/Qwen3.5-4B"


def capture_frame(device: str, width: int, height: int) -> bytes:
    camera = cv2.VideoCapture(device, cv2.CAP_V4L2 if device.startswith("/dev/") else 0)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"无法打开摄像头 {device}")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        ok, frame = camera.read()
        if not ok or frame is None:
            raise RuntimeError(f"无法从 {device} 读取图像")
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("JPEG 编码失败")
        return base64.b64encode(encoded.tobytes()).decode("ascii")
    finally:
        camera.release()


def analyze(
    image_b64: str,
    api_key: str,
    model: str,
    prompt: str | None = None,
    reference_images_b64: list[str] | None = None,
) -> str:
    prompt = prompt or (
        "请分析这张实验室机器人摄像头画面。列出画面中可辨认的所有物体，尽量给出每类物体的数量、"
        "大致位置（左/中/右、前景/背景）和识别置信度。特别检查：电光效应仪器、数据线、电脑、万用表。"
        "不要臆测看不清的物体；看不清时明确写‘无法确定’。请用简洁中文回答。"
    )
    content = []
    for reference in reference_images_b64 or []:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{reference}", "detail": "high"}})
    content.extend([
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}", "detail": "high"}},
            {"type": "text", "text": prompt},
        ])
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.1,
        "max_tokens": 800,
        "enable_thinking": False,
    }
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"硅基流动 API 返回 HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接硅基流动 API: {exc.reason}") from exc
    try:
        message = result["choices"][0]["message"]
        content = message.get("content") or message.get("reasoning_content") or ""
        if not content.strip():
            raise RuntimeError(f"模型返回空内容，响应字段为: {list(message.keys())}")
        return content
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"API 返回格式异常: {result}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description="左臂摄像头实验室场景识别")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()
    api_key = os.environ.get("SILICONFLOW_API_KEY")
    if not api_key:
        print("未找到 SILICONFLOW_API_KEY，请先执行 source ~/.bashrc", file=sys.stderr)
        return 2
    try:
        image = capture_frame(args.device, args.width, args.height)
        print(f"已抓取 {args.device}，正在调用 {args.model} ...")
        print(analyze(image, api_key, args.model))
        return 0
    except Exception as exc:
        print(f"识别失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
