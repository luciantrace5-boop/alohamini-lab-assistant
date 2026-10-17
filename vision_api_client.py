#!/usr/bin/env python3
"""OpenAI-compatible vision API adapter and local safety validation."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

from vision_scene_analyzer import DetectedObject, SceneAnalysis


def _json_from_text(text: str) -> dict[str, Any]:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    match = re.search(r"\{.*\}", candidate, re.DOTALL)
    if match:
        candidate = match.group(0)
    value = json.loads(candidate)
    if not isinstance(value, dict):
        raise ValueError("视觉模型返回值必须是 JSON 对象")
    return value


def validate_scene(data: dict[str, Any], camera: str) -> SceneAnalysis:
    """Normalize untrusted model output and apply conservative safety rules."""
    objects: list[DetectedObject] = []
    for raw in data.get("objects", []):
        if not isinstance(raw, dict) or not isinstance(raw.get("category"), str):
            continue
        count = max(0, int(raw.get("count", 0)))
        confidence = min(1.0, max(0.0, float(raw.get("confidence", 0.0))))
        locations = raw.get("locations", [])
        if not isinstance(locations, list):
            locations = []
        objects.append(DetectedObject(raw["category"], count, [str(x) for x in locations], confidence, str(raw.get("notes", ""))))

    cables_present = "data_cables" in data
    cables = data.get("data_cables", {})
    if not isinstance(cables, dict):
        cables = {}
    cable_visible = bool(cables.get("visible", False))
    raw_risk = cables.get("entanglement_risk", "unknown")
    if isinstance(raw_risk, str) and raw_risk.isdigit():
        raw_risk = int(raw_risk)
    cable_risk = {0: "low", 1: "medium", 2: "high", 3: "unknown"}.get(raw_risk, str(raw_risk))
    cable_fixed = bool(cables.get("robot_fixed_cable", False))
    reasons: list[str] = []
    if not cables_present:
        reasons.append("模型未返回数据线风险字段")
    elif not cable_fixed and (cable_visible or cable_risk in {"medium", "high", "unknown"}):
        reasons.append("检测到数据线或线缆风险")
    if any(o.category in {"person", "obstacle"} and o.count > 0 for o in objects):
        reasons.append("画面中存在人员或障碍物")
    if any(o.confidence < 0.75 and o.count > 0 for o in objects):
        reasons.append("至少一个目标置信度低于 0.75")
    if not objects:
        reasons.append("模型未返回可识别目标")
    safe = not reasons and bool(data.get("safe_for_arm_motion", False))
    return SceneAnalysis(
        scene_id=str(data.get("scene_id", "api-scene")),
        camera=camera,
        timestamp=float(data.get("timestamp", 0.0)),
        objects=objects,
        data_cables=cables,
        safe_for_arm_motion=safe,
        reason="；".join(reasons) if reasons else str(data.get("reason", "模型未报告风险")),
        requires_human_confirmation=not safe,
        dry_run=False,
    )


def call_vision_api_images(images: list[tuple[str, bytes]], *, target: str, categories: tuple[str, ...] = (), _split: bool = True) -> SceneAnalysis:
    if len(images) > 1 and _split:
        results = [call_vision_api_images([item], target=target, categories=categories, _split=False) for item in images]
        merged: dict[str, DetectedObject] = {}
        reasons: list[str] = []
        cable_visible = False
        cable_fixed = True
        risks = {"low": 0, "medium": 1, "high": 2, "unknown": 3}
        max_risk = "low"
        for result in results:
            for obj in result.objects:
                if obj.category not in merged:
                    merged[obj.category] = DetectedObject(obj.category, 0, [], 0.0, obj.notes)
                item = merged[obj.category]
                item.count += obj.count
                item.confidence = max(item.confidence, obj.confidence)
                item.locations.extend([f"{result.camera}:{loc}" for loc in obj.locations])
            cables = result.data_cables
            cable_visible = cable_visible or bool(cables.get("visible", False))
            cable_fixed = cable_fixed and bool(cables.get("robot_fixed_cable", False))
            risk = str(cables.get("entanglement_risk", "unknown"))
            if risks.get(risk, 3) > risks.get(max_risk, 3):
                max_risk = risk
            if result.reason and result.reason not in reasons:
                reasons.append(result.reason)
        return SceneAnalysis(
            scene_id="api-scene-merged",
            camera="+".join(name for name, _ in images),
            timestamp=0.0,
            objects=list(merged.values()),
            data_cables={"visible": cable_visible, "robot_fixed_cable": cable_fixed, "entanglement_risk": max_risk},
            safe_for_arm_motion=all(r.safe_for_arm_motion for r in results),
            reason="；".join(reasons),
            requires_human_confirmation=not all(r.safe_for_arm_motion for r in results),
            dry_run=False,
        )
    url = os.environ.get("VISION_API_URL", "").rstrip("/")
    key = os.environ.get("VISION_API_KEY", "")
    model = os.environ.get("VISION_MODEL", "")
    if not url or not key or not model:
        raise RuntimeError("请先设置 VISION_API_URL、VISION_API_KEY、VISION_MODEL")
    endpoint = url if url.endswith("/chat/completions") else f"{url}/chat/completions"
    category_text = ", ".join(categories) or "epoxy_resin_glue_box, data_cable, person, obstacle"
    prompt = (
        f"分析来自 {', '.join(name for name, _ in images)} 的实验室照片。只返回 JSON，不要 Markdown。"
        f"重点识别目标：{target}。同时识别并计数这些类别：{category_text}。"
        "必须包含 objects、data_cables、safe_for_arm_motion、reason、requires_human_confirmation 字段。"
        "data_cables 必须包含 visible、robot_fixed_cable、entanglement_risk；机械臂自身或摄像头固定线缆不算障碍，"
        "只有可能横跨运动空间或缠绕的外部线缆才算风险。每个目标必须给出 count、locations（left/center/right 等）和 confidence（0到1）。"
        "不要输出任何舵机角度或运动指令。"
    )
    detail = os.environ.get("VISION_IMAGE_DETAIL", "low")
    if detail not in {"low", "high", "auto"}:
        detail = "low"
    content = [{"type": "text", "text": prompt}]
    for name, jpeg in images:
        content.append({"type": "text", "text": f"图像来源：{name}"})
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + __import__("base64").b64encode(jpeg).decode("ascii"), "detail": detail}})
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 1200,
        "stream": False,
        "enable_thinking": os.environ.get("LAB_QA_ENABLE_THINKING", "").strip() == "1",
        "messages": [{"role": "user", "content": content}],
    }
    request = urllib.request.Request(endpoint, data=json.dumps(payload).encode(), headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, method="POST")
    try:
        timeout_s = float(os.environ.get("VISION_API_TIMEOUT", "90"))
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"视觉 API 请求失败: {exc}") from exc
    content = result["choices"][0]["message"]["content"]
    return validate_scene(_json_from_text(result["choices"][0]["message"]["content"]), "+".join(name for name, _ in images))


def call_vision_api(jpeg: bytes, *, camera: str = "global", categories: tuple[str, ...] = ()) -> SceneAnalysis:
    return call_vision_api_images([(camera, jpeg)], target=os.environ.get("VISION_TARGET", "epoxy_resin_glue_box"), categories=categories)
