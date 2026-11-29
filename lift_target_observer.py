#!/usr/bin/env python3
"""Locate an arbitrary text-described object from the lift camera.

This is deliberately a read-only planning tool. It captures a frame, asks a
vision API for one target bounding box, optionally projects the pixel centre
onto a calibrated tabletop, and writes an observation-pose *proposal*. It
never imports motor drivers or sends robot commands.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vision_scene_analyzer import capture_jpeg


def _json_object(value: str) -> dict[str, Any]:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", value, re.DOTALL)
    candidate = fenced.group(1) if fenced else value
    match = re.search(r"\{.*\}", candidate, re.DOTALL)
    if match:
        candidate = match.group(0)
    result = json.loads(candidate)
    if not isinstance(result, dict):
        raise ValueError("模型没有返回 JSON 对象")
    return result


def _vision_request(
    jpeg: bytes,
    target: str,
    *,
    view: str | None = None,
    hint: str = "",
    user_affirmation: str = "",
) -> dict[str, Any]:
    url = os.environ.get("VISION_API_URL", "").rstrip("/")
    key = os.environ.get("VISION_API_KEY", "")
    model = os.environ.get("VISION_MODEL", "")
    if not url or not key or not model:
        raise RuntimeError("请先 source ~/.config/alohamini/vision.env")
    endpoint = url if url.endswith("/chat/completions") else f"{url}/chat/completions"
    view_txt = f"（视角：{view}）" if view else "（可能是升降台广角，也可能是腕部近景）"
    prompt = f"""你是实验室物体定位器。分析这一张相机图片{view_txt}，寻找用户指定目标：{target!r}。
只输出下列 JSON，不要 Markdown，不要解释，不要输出机器人控制命令：
{{
  "found": true,
  "label": "目标的简短中文名称",
  "confidence": 0.0,
  "bbox_norm": [left, top, right, bottom],
  "reason": "简短依据"
}}
bbox_norm 必须是图像宽高归一化到 0..1000 的整数坐标。找不到目标时，found=false，bbox_norm=null。
定位规则：
1. 框只包住用户点名的那一个物体或部件，不要包整台仪器代替旋钮。
2. 面板上有多颗相似旋钮时，必须用印刷字或上下顺序区分。例如 VOLTAGE COARSE / 电压粗调是电压列最上颗；VOLTAGE FINE / 电压细调是其正下方下一颗；CURRENT COARSE / CURRENT FINE 再往下。
3. 看不清印刷字、也分不清上下顺序时，found=false，reason 写「相似部件无法区分」。
4. 不要把机械臂自身、相机、固定线缆当作目标。
5. 名称别名（硬性，禁止望文生义）：
   · 型号 GY-1A = 实验室光源主机（溴钨灯/光纤冷光源类），用户说「光源 / 光纤光源」时就是它。
   · 面板上的「电源 / POWER / ON / OFF」只是**开关印刷字**，绝不能据此判定「这是电源适配器/电源供应器」。
   · 禁止因为机箱方正、像电源盒就 found=false。看见 GY-1A 或溴钨/光纤/光源相关字样 → found=true。
   · 你没有联网检索；不要编造型号含义；按上述实验室常识执行。"""
    if "红" in str(target) and "按钮" in str(target):
        prompt += (
            "\n6. 这次测距目标同时指定了「红色」和「按钮」："
            "只框红色方形按钮的塑料本体，中心取按钮本体。"
            "禁止框按钮旁边的印刷字（开关、电源、OFF、ON、GY-1A）。"
            "禁止框红色数码管、LED 显示屏、红色读数。"
        )
    hint = (hint or os.environ.get("LAB_QA_VISION_HINT", "")).strip()
    user_affirmation = (user_affirmation or os.environ.get("LAB_QA_USER_AFFIRM", "")).strip()
    if hint:
        prompt += (
            f"\n7. 调度模型已看过这张图，它的判断优先于你的犹豫：{hint}。"
            "请按它描述的外观和位置出框。"
        )
    if user_affirmation:
        prompt += (
            f"\n8. 用户已明确确认：{user_affirmation}。"
            "若画面里有用户指的那个物体，禁止因型号或外观犹豫而 found=false，框出它并在 reason 写明采纳了用户确认。"
            "画面里确实没有该物体时仍 found=false。"
        )
    return _vision_chat(endpoint, key, model, prompt, jpeg)


def _compress_jpeg_for_vlm(
    jpeg: bytes,
    *,
    max_side: int = 512,
    quality: int = 70,
) -> bytes:
    """缩小上传图，显著降低多模态延迟（坐标仍按原图归一化语义用 0..1000）。"""
    arr = np.frombuffer(jpeg, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return jpeg
    h, w = img.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 0.999:
        img = cv2.resize(
            img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return enc.tobytes() if ok else jpeg


def _vision_request_lift_landmark(
    lift_jpeg: bytes,
    target: str,
    *,
    detail: str | None = None,
    max_side: int | None = None,
    quality: int | None = None,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """只看升降台图标地标（无夹爪）。腕点由几何对应，不进 VLM。"""
    url = os.environ.get("VISION_API_URL", "").rstrip("/")
    key = os.environ.get("VISION_API_KEY", "")
    model = (
        os.environ.get("VISION_STEREO_MODEL")
        or os.environ.get("ACT_STEREO_MODEL")
        or os.environ.get("VISION_MODEL", "")
    )
    if not url or not key or not model:
        raise RuntimeError("请先 source ~/.config/alohamini/vision.env")
    endpoint = url if url.endswith("/chat/completions") else f"{url}/chat/completions"
    prompt = f"""实验室升降台相机（图中无机械臂夹爪）。地标：{target!r}
只标面板上用户要的那一个控件/可按区，禁止标整机外壳、线缆、桌面。
翘板/船型：打开瞄准靠近「ON」一侧可按区，关闭瞄准靠近「OFF」一侧；勿写死上下。平按按钮瞄准本体中心。
只输出JSON：
{{"found":true,"label":"...","landmark":"...","confidence":0.9,"bbox_norm":[l,t,r,b],"uv_norm":[u,v],"on_side":"up|down|left|right","on_feature":"...","reason":"..."}}
坐标0..1000。bbox紧包可按区；uv为瞄准点。找不到则found=false。"""
    detail = detail or os.environ.get("VISION_STEREO_DETAIL", "low")
    if timeout_s is None:
        timeout_s = float(
            os.environ.get("VISION_STEREO_TIMEOUT", os.environ.get("VISION_API_TIMEOUT", "60"))
        )
    if max_side is None:
        max_side = int(os.environ.get("VISION_STEREO_MAX_SIDE", "512"))
    if quality is None:
        quality = int(os.environ.get("VISION_STEREO_JPEG_QUALITY", "70"))
    lift_s = _compress_jpeg_for_vlm(lift_jpeg, max_side=int(max_side), quality=int(quality))
    return _vision_chat(
        endpoint,
        key,
        model,
        prompt,
        lift_s,
        max_tokens=int(os.environ.get("VISION_STEREO_MAX_TOKENS", "220")),
        image_labels=("升降台",),
        detail=detail,
        timeout_s=timeout_s,
        enable_thinking=False,
    )


def _refine_lift_landmark_crop(
    lift_jpeg: bytes,
    target: str,
    raw: dict[str, Any],
    wh: tuple[int, int],
) -> dict[str, Any]:
    """粗框放大后再问一次，把返回的瞄准点映回全图。

    全图里开关只有几十像素，模型的框经常比开关大。放大后仍用它给出的 uv，
    不再按框的比例另取一点。
    """
    bbox = raw.get("bbox_norm")
    if not raw.get("found") or not isinstance(bbox, list) or len(bbox) != 4:
        return raw
    width, height = int(wh[0]), int(wh[1])
    try:
        left, top, right, bottom = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return raw
    x0 = left * width / 1000.0
    y0 = top * height / 1000.0
    x1 = right * width / 1000.0
    y1 = bottom * height / 1000.0
    bw = max(16.0, x1 - x0)
    bh = max(16.0, y1 - y0)
    pad_x = max(48.0, bw)
    pad_y = max(48.0, bh)
    cx0 = int(max(0, round(min(x0, x1) - pad_x)))
    cy0 = int(max(0, round(min(y0, y1) - pad_y)))
    cx1 = int(min(width, round(max(x0, x1) + pad_x)))
    cy1 = int(min(height, round(max(y0, y1) + pad_y)))
    if cx1 - cx0 < 32 or cy1 - cy0 < 32:
        return raw
    arr = np.frombuffer(lift_jpeg, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return raw
    crop = img[cy0:cy1, cx0:cx1]
    ok, enc = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return raw
    try:
        refined = _vision_request_lift_landmark(
            enc.tobytes(),
            target,
            detail="high",
            max_side=max(crop.shape[0], crop.shape[1], 512),
            quality=90,
        )
    except Exception as exc:
        raw = dict(raw)
        raw["crop_refine_error"] = str(exc)
        return raw
    if not refined.get("found") or not refined.get("uv_norm"):
        raw = dict(raw)
        raw["crop_refine"] = "not_found"
        return raw
    uv = _uv_norm_to_px(refined.get("uv_norm"), crop.shape[1], crop.shape[0])
    if uv is None:
        return raw
    u = float(np.clip(cx0 + uv[0], 0, width - 1))
    v = float(np.clip(cy0 + uv[1], 0, height - 1))
    out = dict(raw)
    out["uv_norm"] = [round(u * 1000.0 / width, 1), round(v * 1000.0 / height, 1)]
    out["uv_norm_full"] = list(raw.get("uv_norm") or [])
    box = refined.get("bbox_norm")
    if isinstance(box, list) and len(box) == 4:
        try:
            bl, bt, br, bb = [float(x) for x in box]
            fx0 = cx0 + bl * crop.shape[1] / 1000.0
            fy0 = cy0 + bt * crop.shape[0] / 1000.0
            fx1 = cx0 + br * crop.shape[1] / 1000.0
            fy1 = cy0 + bb * crop.shape[0] / 1000.0
            out["bbox_norm"] = [
                round(fx0 * 1000.0 / width, 1),
                round(fy0 * 1000.0 / height, 1),
                round(fx1 * 1000.0 / width, 1),
                round(fy1 * 1000.0 / height, 1),
            ]
        except (TypeError, ValueError):
            pass
    out["crop_refine"] = "ok"
    out["reason"] = str(refined.get("reason") or raw.get("reason") or "")
    if refined.get("on_side"):
        out["on_side"] = refined.get("on_side")
    if refined.get("on_feature"):
        out["on_feature"] = refined.get("on_feature")
    return out


def _vision_request_stereo_pair(
    lift_jpeg: bytes,
    wrist_jpeg: bytes,
    target: str,
) -> dict[str, Any]:
    """单次请求：升降台图 + 腕相机图，强制标用户描述的同一地标。"""
    url = os.environ.get("VISION_API_URL", "").rstrip("/")
    key = os.environ.get("VISION_API_KEY", "")
    # 默认跟主模型；可用 VISION_STEREO_MODEL 覆盖
    model = (
        os.environ.get("VISION_STEREO_MODEL")
        or os.environ.get("ACT_STEREO_MODEL")
        or os.environ.get("VISION_MODEL", "")
    )
    if not url or not key or not model:
        raise RuntimeError("请先 source ~/.config/alohamini/vision.env")
    endpoint = url if url.endswith("/chat/completions") else f"{url}/chat/completions"
    prompt = f"""双目对应。图1=升降台，图2=腕相机。地标：{target!r}
两图标必须是同一物理点（同一控件同一位置），禁止两图各标不同物体。
禁止把机械臂、夹爪、手指、线缆标成目标；腕图里爪子只是遮挡，目标仍是面板上的地标。
以用户描述为准（本体/印刷字等）。翘板/船型：打开瞄准靠近「ON」一侧可按区，关闭瞄准靠近「OFF」一侧；勿写死上下（可能倒装/横装）。平按按钮瞄准本体中心。
只输出JSON：
{{"found":true,"label":"...","landmark":"...","confidence":0.9,"lift_bbox_norm":[l,t,r,b],"wrist_bbox_norm":[l,t,r,b],"lift_uv_norm":[u,v],"wrist_uv_norm":[u,v],"on_side":"up|down|left|right","on_feature":"...","reason":"..."}}
on_side=相对翘板中心，ON印刷字方向。坐标0..1000。bbox紧包可按区；uv为瞄准点。找不到则found=false。"""
    detail = os.environ.get("VISION_STEREO_DETAIL", "low")
    timeout_s = float(
        os.environ.get("VISION_STEREO_TIMEOUT", os.environ.get("VISION_API_TIMEOUT", "60"))
    )
    max_side = int(os.environ.get("VISION_STEREO_MAX_SIDE", "512"))
    quality = int(os.environ.get("VISION_STEREO_JPEG_QUALITY", "70"))
    lift_s = _compress_jpeg_for_vlm(lift_jpeg, max_side=max_side, quality=quality)
    wrist_s = _compress_jpeg_for_vlm(wrist_jpeg, max_side=max_side, quality=quality)
    return _vision_chat(
        endpoint,
        key,
        model,
        prompt,
        lift_s,
        extra_jpegs=[wrist_s],
        max_tokens=int(os.environ.get("VISION_STEREO_MAX_TOKENS", "280")),
        image_labels=("图1升降台", "图2腕相机"),
        detail=detail,
        timeout_s=timeout_s,
        enable_thinking=False,
    )


def _vision_request_knob_column(jpeg: bytes) -> dict[str, Any]:
    """一次检出面板上一列旋钮，强制按从上到下给出互不重合的框。"""
    url = os.environ.get("VISION_API_URL", "").rstrip("/")
    key = os.environ.get("VISION_API_KEY", "")
    model = os.environ.get("VISION_MODEL", "")
    if not url or not key or not model:
        raise RuntimeError("请先 source ~/.config/alohamini/vision.env")
    endpoint = url if url.endswith("/chat/completions") else f"{url}/chat/completions"
    prompt = """你是实验室面板读数器。看这张近景图，找出电源/仪器面板上用于调节的旋钮列（通常在显示窗右侧，上下排列）。
只输出下列 JSON，不要 Markdown，不要解释：
{
  "found": true,
  "knobs": [
    {
      "order": 1,
      "label_en": "VOLTAGE COARSE",
      "label_zh": "电压粗调旋钮",
      "confidence": 0.0,
      "bbox_norm": [left, top, right, bottom]
    }
  ],
  "reason": "简短依据"
}
要求：
1. order 必须严格从上到下：1=最上方那颗。
2. 每颗旋钮一个框，只包旋钮本体，不要包整机；相邻框中心的垂直间距必须明显分开，禁止两个框几乎重合。
3. label_en 尽量抄面板印刷字（VOLTAGE/CURRENT + COARSE/FINE）；看不清印刷字时仍按上下顺序给出，label_en 可空，但 label_zh 要写「从上数第N颗旋钮」。
4. 找不到旋钮列时 found=false，knobs=[]。
5. 不要把机械臂夹爪、线缆当旋钮。"""
    return _vision_chat(endpoint, key, model, prompt, jpeg, max_tokens=900)


def _vision_chat(
    endpoint: str,
    key: str,
    model: str,
    prompt: str,
    jpeg: bytes,
    *,
    extra_jpegs: list[bytes] | None = None,
    image_labels: tuple[str, ...] | None = None,
    max_tokens: int = 500,
    detail: str | None = None,
    timeout_s: float | None = None,
    enable_thinking: bool | None = None,
) -> dict[str, Any]:
    detail_use = detail or os.environ.get("VISION_IMAGE_DETAIL", "high")
    if detail_use not in {"low", "high", "auto"}:
        detail_use = "high"
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    images = [jpeg, *(extra_jpegs or [])]
    for idx, blob in enumerate(images):
        if image_labels and idx < len(image_labels):
            content.append({"type": "text", "text": image_labels[idx]})
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/jpeg;base64," + base64.b64encode(blob).decode("ascii"),
                    "detail": detail_use,
                },
            }
        )
    # Qwen3.5 在 SiliconFlow 上：省略 enable_thinking 时默认开思考，
    # 双图请求会烧掉大量 reasoning_tokens（实测 ~900）导致 20s+ 甚至超时。
    # 必须显式传 false；仅当调用方/环境要求时才 true。
    think = (
        bool(enable_thinking)
        if enable_thinking is not None
        else os.environ.get("LAB_QA_ENABLE_THINKING", "").strip() == "1"
    )
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "enable_thinking": think,
        "messages": [{"role": "user", "content": content}],
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    timeout = float(
        timeout_s
        if timeout_s is not None
        else os.environ.get("VISION_API_TIMEOUT", "120")
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            api_result = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"视觉 API 请求失败: {exc}") from exc
    content = api_result["choices"][0]["message"]["content"]
    if content in (None, ""):
        content = api_result["choices"][0]["message"].get("reasoning_content") or ""
    if isinstance(content, list):
        content = "".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
    return _json_object(str(content))


def _normalize_detection(
    raw: dict[str, Any],
    width: int,
    height: int,
    *,
    bbox_key: str = "bbox_norm",
) -> dict[str, Any]:
    found = raw.get("found") is True
    confidence_raw = raw.get("confidence", 0.0)
    confidence = 0.0
    confidence_valid = not isinstance(confidence_raw, bool)
    if confidence_valid:
        try:
            confidence = float(confidence_raw)
        except (TypeError, ValueError, OverflowError):
            confidence_valid = False
    confidence_valid = (
        confidence_valid and np.isfinite(confidence) and 0.0 <= confidence <= 1.0
    )
    output: dict[str, Any] = {
        "found": found and confidence_valid,
        "label": str(raw.get("label", "")),
        "confidence": confidence,
        "reason": str(raw.get("reason", "")),
        "bbox_px": None,
        "pixel_center": None,
    }
    if raw.get("landmark"):
        output["landmark"] = str(raw.get("landmark"))
    if found and not confidence_valid:
        output["reason"] = "置信度不是 [0,1] 内的有限数值"
        return output
    bbox = raw.get(bbox_key)
    if not output["found"] or not isinstance(bbox, list) or len(bbox) != 4:
        output["found"] = False
        output["reason"] = output["reason"] or "未得到有效目标框"
        return output
    try:
        if any(isinstance(value, bool) for value in bbox):
            raise ValueError("布尔值不能作为框坐标")
        left, top, right, bottom = [float(x) for x in bbox]
    except (TypeError, ValueError, OverflowError):
        output["found"] = False
        output["reason"] = "目标框不是数值"
        return output
    if not np.isfinite([left, top, right, bottom]).all():
        output["found"] = False
        output["reason"] = "目标框包含非有限坐标"
        return output
    if not (0.0 <= left < right <= 1000.0 and 0.0 <= top < bottom <= 1000.0):
        output["found"] = False
        output["reason"] = "目标框越界或坐标顺序无效"
        return output
    if right - left < 2 or bottom - top < 2:
        output["found"] = False
        output["reason"] = "目标框面积过小"
        return output
    box_px = [round(left * width / 1000), round(top * height / 1000), round(right * width / 1000), round(bottom * height / 1000)]
    output["bbox_px"] = box_px
    output["pixel_center"] = [round((box_px[0] + box_px[2]) / 2, 1), round((box_px[1] + box_px[3]) / 2, 1)]
    return output


def normalize_on_side(raw) -> str | None:
    """把模型/文案里的 ON 方向归一成 up|down|left|right。"""
    if raw is None:
        return None
    t = str(raw).strip().lower()
    table = {
        "up": "up",
        "down": "down",
        "left": "left",
        "right": "right",
        "上": "up",
        "下": "down",
        "左": "left",
        "右": "right",
        "上方": "up",
        "下方": "down",
        "左侧": "left",
        "右侧": "right",
        "top": "up",
        "bottom": "down",
    }
    if t in table:
        return table[t]
    for k, v in table.items():
        if k and k in t:
            return v
    return None


def opposite_side(side: str | None) -> str | None:
    return {"up": "down", "down": "up", "left": "right", "right": "left"}.get(
        side or "", None
    )


def uv_frac_toward_side(side: str | None, *, edge_frac: float = 0.32) -> tuple[float, float]:
    """框内瞄准分数 (u_frac, v_frac)：朝给定 side 偏移，中心为 (0.5,0.5)。"""
    e = float(np.clip(edge_frac, 0.15, 0.45))
    return {
        "up": (0.5, e),
        "down": (0.5, 1.0 - e),
        "left": (e, 0.5),
        "right": (1.0 - e, 0.5),
    }.get(side or "", (0.5, 0.5))


def infer_on_side_from_text(target: str = "", landmark: str = "", on_feature: str = "") -> str | None:
    text = f"{target} {landmark} {on_feature}"
    if any(k in text for k in ("ON上", "上半可按", "上方ON", "on上", "朝上")):
        return "up"
    if any(k in text for k in ("ON下", "下半可按", "下方ON", "on下", "朝下")):
        return "down"
    if any(k in text for k in ("ON左", "左侧可按", "左边ON")):
        return "left"
    if any(k in text for k in ("ON右", "右侧可按", "右边ON")):
        return "right"
    return None


def infer_switch_aim_policy(
    target: str = "",
    landmark: str = "",
    *,
    intent: str | None = None,
    on_side: str | None = None,
    on_feature: str = "",
) -> dict[str, Any]:
    """开关瞄准：翘板打开→朝 ON 印刷方向；关闭→朝 OFF（ON 的反方向）；平按→中心。

    不写死「往上」：on_side 来自双目模型或文案，适配倒装/横装。
    """
    text = f"{target} {landmark}".strip()
    text_l = text.lower()
    env_intent = (intent or os.environ.get("ACT_PRESS_INTENT") or "").strip().lower()
    if env_intent in {"open", "on", "打开", "开启", "翻开"}:
        intent_n = "open"
    elif env_intent in {"close", "off", "关闭", "关上", "关掉"}:
        intent_n = "close"
    elif any(
        k in text
        for k in ("打开", "开启", "翻开", "拨到ON", "靠近ON", "ON可按", "ON上半", "上半可按")
    ):
        intent_n = "open"
    elif any(
        k in text
        for k in ("关闭", "关上", "关掉", "拨到OFF", "靠近OFF", "OFF可按", "OFF下半", "下半可按")
    ):
        intent_n = "close"
    else:
        intent_n = "press"

    rocker = any(k in text for k in ("翘板", "船型", "rocker", "ROCKER", "POWER翘板"))
    flat = (not rocker) and any(
        k in text for k in ("平按", "轻触", "按钮", "按键", "圆形按", "pushbutton", "push button")
    )
    if (not rocker) and (not flat) and ("power" in text_l or "电源" in text) and (
        "绿" in text or "开关" in text
    ):
        rocker = True

    side = normalize_on_side(on_side) or infer_on_side_from_text(
        target, landmark, on_feature
    )
    env_side = normalize_on_side(os.environ.get("ACT_ROCKER_ON_SIDE"))
    if env_side:
        side = env_side

    # 0.42：仍在所要求的那一半里，但离开外沿。0.32 会贴到框顶，再经腕图匹配就出到右上角。
    edge = float(os.environ.get("ACT_ROCKER_AIM_EDGE_FRAC", "0.42"))
    if rocker and intent_n in {"open", "press"}:
        # press 未指明时按打开：朝 ON
        aim_side = side
        kind = "rocker"
    elif rocker and intent_n == "close":
        aim_side = opposite_side(side) if side else None
        kind = "rocker"
    else:
        aim_side, kind = None, ("flat" if flat else "unknown")

    u_frac, v_frac = uv_frac_toward_side(aim_side, edge_frac=edge)
    bias = bool(kind == "rocker" and aim_side is not None)
    if kind == "rocker" and not bias:
        # 不知 ON 方向时不强行偏上，保持中心（避免倒装误瞄）
        u_frac, v_frac = 0.5, 0.5

    return {
        "kind": kind,
        "intent": intent_n,
        "on_side": side,
        "aim_side": aim_side,
        "u_frac": float(u_frac),
        "v_frac": float(v_frac),
        "bias": bias,
    }


def _frac_in_roi(u: float, v: float, roi) -> tuple[float, float]:
    """瞄准点在补丁里的相对位置，并收进框内，避免贴边后再被映到角上。"""
    x0, y0, x1, y1 = [float(x) for x in roi]
    ru = (float(u) - x0) / max(1.0, x1 - x0)
    rv = (float(v) - y0) / max(1.0, y1 - y0)
    return float(np.clip(ru, 0.28, 0.72)), float(np.clip(rv, 0.28, 0.72))


def _map_frac_to_box(frac: tuple[float, float], box) -> list[float]:
    x0, y0, x1, y1 = [float(x) for x in box]
    return [
        round(x0 + frac[0] * (x1 - x0), 1),
        round(y0 + frac[1] * (y1 - y0), 1),
    ]


def _solid_green_bbox(mask: np.ndarray, x: int, y: int, bw: int, bh: int) -> list[int] | None:
    """外接框会把圆角和渗进黑块的绿尾巴算进去，下沿就偏低。

    只保留行、列绿色像素达到峰值约七成的那一段，当作绿窗的直边。
    """
    roi = mask[y : y + bh, x : x + bw]
    if roi.size == 0:
        return None
    row_n = np.count_nonzero(roi, axis=1)
    col_n = np.count_nonzero(roi, axis=0)
    if int(row_n.max()) <= 0 or int(col_n.max()) <= 0:
        return None
    row_min = max(3, int(round(0.7 * float(row_n.max()))))
    col_min = max(3, int(round(0.7 * float(col_n.max()))))
    ys = np.flatnonzero(row_n >= row_min)
    xs = np.flatnonzero(col_n >= col_min)
    if ys.size == 0 or xs.size == 0:
        return None
    return [
        int(x + xs[0]),
        int(y + ys[0]),
        int(x + xs[-1] + 1),
        int(y + ys[-1] + 1),
    ]


def _cut_lower_seam(value: np.ndarray, bbox: list[int]) -> list[int]:
    """亮绿窗下面还有一块较暗、但仍被当成绿色的区域。

    分界是框中部的一道缝：亮度从峰值掉到六成以下并保持暗。下沿收到这道缝。
    """
    x0, y0, x1, y1 = bbox
    roi = value[y0:y1, x0:x1]
    if roi.shape[0] < 6:
        return bbox
    row_v = roi.mean(axis=1)
    peak_i = int(np.argmax(row_v))
    peak = float(row_v[peak_i])
    if peak < 40.0:
        return bbox
    thresh = 0.6 * peak
    for i in range(peak_i + 1, int(row_v.shape[0]) - 1):
        if float(row_v[i]) < thresh and float(row_v[i + 1]) < thresh:
            return [x0, y0, x1, int(y0 + i)]
    return bbox


def color_blob_centroid(jpeg: bytes, bbox_px, target: str = "") -> list[float] | None:
    """框内色块重心。不用矩形中心，也不用框边。"""
    if not bbox_px or len(bbox_px) < 4:
        return None
    img = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    height, width = img.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in bbox_px[:4]]
    x0, x1 = sorted((max(0, min(width - 1, x0)), max(0, min(width, x1))))
    y0, y1 = sorted((max(0, min(height - 1, y0)), max(0, min(height, y1))))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    text = str(target or "")
    if "红" in text:
        mask = cv2.bitwise_or(
            cv2.inRange(hsv, (0, 70, 40), (12, 255, 255)),
            cv2.inRange(hsv, (168, 70, 40), (180, 255, 255)),
        )
    elif "绿" in text:
        mask = cv2.inRange(hsv, (35, 50, 40), (95, 255, 255))
    elif "蓝" in text:
        mask = cv2.inRange(hsv, (95, 50, 40), (135, 255, 255))
    else:
        mask = cv2.inRange(hsv, (0, 60, 40), (180, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    moments = cv2.moments(mask)
    if float(moments["m00"]) < 25.0:
        return None
    return [
        float(x0 + moments["m10"] / moments["m00"]),
        float(y0 + moments["m01"] / moments["m00"]),
    ]


def aim_uv_from_color(det: dict, jpeg: bytes, target: str) -> dict:
    """测距点改成色块重心。色块不够时才退回框心。"""
    box_uv = det.get("pixel_center")
    centroid = color_blob_centroid(jpeg, det.get("bbox_px"), target)
    if centroid is not None:
        det["pixel_center"] = [round(centroid[0], 1), round(centroid[1], 1)]
        det["point_source"] = "color_centroid"
        det["bbox_center"] = box_uv
    else:
        det["point_source"] = "bbox_center"
    return det


def _green_blobs(jpeg: bytes, *, min_area: float = 40.0) -> list[dict[str, Any]]:
    arr = np.frombuffer(jpeg, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return []
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    raw = cv2.inRange(hsv, (35, 40, 40), (95, 255, 255))
    mask = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rows = []
    for cnt in cnts:
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        bbox = _solid_green_bbox(raw, int(x), int(y), int(bw), int(bh))
        if bbox is None:
            continue
        bbox = _cut_lower_seam(hsv[:, :, 2], bbox)
        rows.append({"area": area, "bbox": bbox})
    rows.sort(key=lambda row: row["area"], reverse=True)
    return rows


def _blob_near_uv(blobs: list[dict[str, Any]], uv, *, pad: float = 12.0) -> dict[str, Any] | None:
    """取种子附近最大的绿窗。

    最近的一块经常是开关底下的细边，高度只有几像素，比例会被算成 0。
    """
    if uv is None or len(uv) < 2:
        return None
    u, v = float(uv[0]), float(uv[1])
    near: list[dict[str, Any]] = []
    for blob in blobs:
        x0, y0, x1, y1 = blob["bbox"]
        du = 0.0 if x0 - pad <= u <= x1 + pad else min(abs(u - x0), abs(u - x1))
        dv = 0.0 if y0 - pad <= v <= y1 + pad else min(abs(v - y0), abs(v - y1))
        dist = (du * du + dv * dv) ** 0.5
        if dist <= 40.0:
            near.append(blob)
    if not near:
        return None
    return max(near, key=lambda blob: float(blob["area"]))


def align_wrist_uv_with_lift_green(
    lift_jpeg: bytes,
    wrist_jpeg: bytes,
    lift_uv,
    wrist_uv,
) -> dict[str, Any]:
    """两台都把点放在各自绿窗上的同一相对位置。

    水平用绿窗中心，不沿用视觉模型偏到开关外面的横坐标。
    上下用升降台原标点在绿窗里的高度比例，腕图用同一个比例。
    """
    lift_blob = _blob_near_uv(_green_blobs(lift_jpeg), lift_uv)
    wrist_blob = _blob_near_uv(_green_blobs(wrist_jpeg), wrist_uv)
    if lift_blob is None or wrist_blob is None or wrist_uv is None or lift_uv is None:
        return {"ok": False, "reason": "no_green_frame"}
    lx0, ly0, lx1, ly1 = [float(v) for v in lift_blob["bbox"]]
    wx0, wy0, wx1, wy1 = [float(v) for v in wrist_blob["bbox"]]
    if ly1 <= ly0 + 2 or wy1 <= wy0 + 2:
        return {"ok": False, "reason": "green_too_thin"}
    fv = float(np.clip((float(lift_uv[1]) - ly0) / (ly1 - ly0), 0.0, 1.0))
    wrist_fv = float(np.clip((float(wrist_uv[1]) - wy0) / (wy1 - wy0), 0.0, 1.0))
    lift_pt = [round(0.5 * (lx0 + lx1), 1), round(ly0 + fv * (ly1 - ly0), 1)]
    wrist_pt = [round(0.5 * (wx0 + wx1), 1), round(wy0 + fv * (wy1 - wy0), 1)]
    return {
        "ok": True,
        "pixel_center": wrist_pt,
        "lift_pixel_center": lift_pt,
        "lift_v_frac": round(fv, 3),
        "wrist_v_frac_before": round(wrist_fv, 3),
        "lift_green_bbox": lift_blob["bbox"],
        "wrist_green_bbox": wrist_blob["bbox"],
    }


def apply_green_window_centers(
    pair: dict[str, Any],
    lift_jpeg: bytes,
    wrist_jpeg: bytes,
) -> dict[str, Any]:
    """两台都改成绿窗水平中心，上下共用升降台原标点的高度比例。"""
    lift_uv_now = (pair.get("lift") or {}).get("pixel_center")
    wrist_uv_now = (pair.get("wrist") or {}).get("pixel_center")
    if not lift_uv_now or not wrist_uv_now:
        return pair
    aligned = align_wrist_uv_with_lift_green(
        lift_jpeg, wrist_jpeg, lift_uv_now, wrist_uv_now
    )
    pair["wrist_green_align"] = aligned
    if not aligned.get("ok"):
        return pair
    w = dict(pair.get("wrist") or {})
    w["pixel_center_before_green_align"] = list(wrist_uv_now)
    w["pixel_center"] = aligned["pixel_center"]
    w["point_source"] = f"{w.get('point_source') or 'geom'}+green_center"
    w["found"] = True
    pair["wrist"] = w
    lift_now = dict(pair.get("lift") or {})
    lift_now["pixel_center_before_green_align"] = list(lift_uv_now)
    lift_now["pixel_center"] = aligned["lift_pixel_center"]
    lift_now["point_source"] = f"{lift_now.get('point_source') or 'lift'}+green_center"
    pair["lift"] = lift_now
    pair["found"] = True
    return pair


def aim_uv_on_bbox(
    bbox_px, v_frac: float = 0.5, u_frac: float = 0.5
) -> list[float] | None:
    """在框内取瞄准点：u/v_frac∈[0,1]，(0.5,0.5)=中心；v 向下增大。"""
    if not bbox_px or len(bbox_px) != 4:
        return None
    x0, y0, x1, y1 = [float(v) for v in bbox_px]
    if x1 <= x0 + 1 or y1 <= y0 + 1:
        return None
    u = x0 + float(np.clip(u_frac, 0.0, 1.0)) * (x1 - x0)
    v = y0 + float(np.clip(v_frac, 0.0, 1.0)) * (y1 - y0)
    return [round(u, 1), round(v, 1)]


def snap_point_to_green_rocker(
    jpeg: bytes,
    seed_uv,
    bbox_px=None,
    *,
    expand_up_px: int = 90,
    expand_pad_px: int = 40,
    v_frac: float = 0.5,
    u_frac: float = 0.5,
    full_frame_fallback: bool = True,
) -> dict[str, Any]:
    """VLM 常把点标到 OFF 字上：搜绿色翘板，按 (u_frac,v_frac) 取瞄准点（朝 ON/OFF 侧）。

    局部 ROI 找不到绿时，可回退到排除底部夹爪带的全幅搜索（可选保留方案，非同点主路径）。
    """
    arr = np.frombuffer(jpeg, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or seed_uv is None or len(seed_uv) < 2:
        return {"ok": False, "reason": "no_image_or_seed"}
    h, w = img.shape[:2]
    su, sv = float(seed_uv[0]), float(seed_uv[1])
    exclude_bottom = float(os.environ.get("ACT_STEREO_PATCH_EXCLUDE_BOTTOM", "0.38"))
    search_h = max(32, int(round(h * (1.0 - max(0.0, min(0.7, exclude_bottom))))))

    def _search(x0: int, y0: int, x1: int, y1: int, *, mode: str) -> dict[str, Any]:
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w - 1, x1), min(h - 1, y1)
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            return {"ok": False, "reason": "bad_roi", "mode": mode}
        roi = img[y0 : y1 + 1, x0 : x1 + 1]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (35, 40, 40), (95, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return {"ok": False, "reason": "no_green", "roi": [x0, y0, x1, y1], "mode": mode}
        cnt = max(cnts, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))
        if area < 25.0:
            return {"ok": False, "reason": "green_too_small", "area": area, "mode": mode}
        bx, by, bw, bh = cv2.boundingRect(cnt)
        gx0, gy0 = x0 + bx, y0 + by
        gx1, gy1 = gx0 + bw, gy0 + bh
        uf = float(np.clip(u_frac, 0.15, 0.85))
        vf = float(np.clip(v_frac, 0.15, 0.85))
        cx = gx0 + uf * bw
        cy = gy0 + vf * bh
        mom = cv2.moments(cnt)
        m00 = max(float(mom["m00"]), 1e-6)
        return {
            "ok": True,
            "pixel_center": [round(cx, 1), round(cy, 1)],
            "centroid_uv": [
                round(x0 + float(mom["m10"] / m00), 1),
                round(y0 + float(mom["m01"] / m00), 1),
            ],
            "green_bbox_px": [int(gx0), int(gy0), int(gx1), int(gy1)],
            "u_frac": uf,
            "v_frac": vf,
            "seed_uv": [su, sv],
            "shift_px": [round(cx - su, 1), round(cy - sv, 1)],
            "area_px": area,
            "roi": [x0, y0, x1, y1],
            "mode": mode,
        }

    if bbox_px and len(bbox_px) == 4:
        x0, y0, x1, y1 = [int(v) for v in bbox_px]
    else:
        x0, y0 = int(su - expand_pad_px), int(sv - expand_up_px)
        x1, y1 = int(su + expand_pad_px), int(sv + expand_pad_px)
    y0 = min(y0, int(sv - expand_up_px))
    x0 = max(0, x0 - expand_pad_px)
    y0 = max(0, y0)
    x1 = min(w - 1, x1 + expand_pad_px)
    y1 = min(h - 1, max(y1, int(sv + 10)))
    snap = _search(x0, y0, x1, y1, mode="seed_roi")
    if snap.get("ok"):
        return snap
    if full_frame_fallback:
        fb = _search(0, 0, w - 1, search_h - 1, mode="full_frame_no_gripper")
        if fb.get("ok"):
            fb["fallback_from"] = snap.get("reason")
            return fb
        return fb
    return snap


def refine_stereo_pair_green(
    lift_jpeg: bytes,
    wrist_jpeg: bytes,
    pair: dict[str, Any],
    *,
    cameras: tuple[str, ...] = ("wrist",),
    max_shift_px: float = 100.0,
    v_frac: float = 0.5,
    u_frac: float = 0.5,
) -> dict[str, Any]:
    """VLM 点之后用绿色翘板瞄准点纠正。默认只改腕图。"""
    out = dict(pair)
    lift = dict(pair.get("lift") or {})
    wrist = dict(pair.get("wrist") or {})
    mapping = {"lift": (lift_jpeg, lift), "wrist": (wrist_jpeg, wrist)}
    touched = False
    biased = abs(float(u_frac) - 0.5) > 1e-3 or abs(float(v_frac) - 0.5) > 1e-3
    # 全幅绿回退时允许更大位移（种子在夹爪/假匹配上时）
    max_shift_full = float(os.environ.get("ACT_STEREO_GREEN_FULL_SHIFT_PX", "420"))
    for name in cameras:
        if name not in mapping:
            continue
        jpeg, det = mapping[name]
        if not det.get("pixel_center"):
            continue
        # 腕图：若 bbox 像夹爪（偏下），不要用 bbox 限 ROI
        bbox = det.get("bbox_px")
        seed = det["pixel_center"]
        use_bbox = bbox
        if name == "wrist" and bbox and len(bbox) == 4:
            cy = 0.5 * (float(bbox[1]) + float(bbox[3]))
            # 相对 480 高；若中心在下半且偏夹爪，忽略 bbox
            if cy > 280:
                use_bbox = None
        snap = snap_point_to_green_rocker(
            jpeg,
            seed,
            use_bbox,
            v_frac=v_frac,
            u_frac=u_frac,
            full_frame_fallback=True,
        )
        det["green_snap"] = snap
        if not snap.get("ok"):
            continue
        shift = snap.get("shift_px") or [0, 0]
        lim = max_shift_full if snap.get("mode") == "full_frame_no_gripper" else max_shift_px
        if (shift[0] ** 2 + shift[1] ** 2) ** 0.5 > lim:
            snap["applied"] = False
            snap["reject"] = f"shift_too_large>{lim}"
            continue
        # 保留最早 VLM 点
        if "pixel_center_vlm" not in det:
            det["pixel_center_vlm"] = list(det["pixel_center"])
        det["pixel_center"] = snap["pixel_center"]
        if snap.get("green_bbox_px"):
            det["bbox_px"] = list(snap["green_bbox_px"])
        tag = "green_aim_on" if biased else "green_centroid"
        det["point_source"] = f"{det.get('point_source') or 'vlm'}+{tag}"
        snap["applied"] = True
        touched = True
    out["lift"] = lift
    out["wrist"] = wrist
    if touched:
        out["method"] = str(pair.get("method") or "stereo_pair_vlm") + "+green"
    return out


def apply_switch_aim_to_pair(
    pair: dict[str, Any],
    policy: dict[str, Any],
    *,
    cameras: tuple[str, ...] = ("lift", "wrist"),
) -> dict[str, Any]:
    """无绿 snap 时：按 ON 方向策略在检测框内重瞄。"""
    if not policy.get("bias"):
        return pair
    out = dict(pair)
    touched = False
    for name in cameras:
        det = dict(out.get(name) or {})
        if not det.get("bbox_px"):
            continue
        src = str(det.get("point_source") or "")
        if "green_" in src:
            continue
        aimed = aim_uv_on_bbox(
            det["bbox_px"],
            v_frac=float(policy.get("v_frac", 0.5)),
            u_frac=float(policy.get("u_frac", 0.5)),
        )
        if aimed is None:
            continue
        det["pixel_center_before_aim"] = list(det.get("pixel_center") or [])
        det["pixel_center"] = aimed
        det["point_source"] = (
            f"{src or 'vlm'}+bbox_aim_{policy.get('intent')}_{policy.get('aim_side')}"
        )
        det["aim_policy"] = policy
        out[name] = det
        touched = True
    if touched:
        out["aim_policy"] = policy
        out["method"] = str(pair.get("method") or "stereo_pair_vlm") + "+aim"
    return out


def _should_green_snap(target: str, landmark: str) -> bool:
    """绿色质心/朝 ON 偏置：可选，非同点主路径（默认 auto=仅绿/翘板关键词时启用）。"""
    mode = os.environ.get("ACT_STEREO_GREEN_SNAP", "auto").strip().lower()
    if mode in {"0", "off", "false", "no"}:
        return False
    if mode in {"1", "on", "true", "yes"}:
        return True
    text = f"{target} {landmark}"
    return any(k in text for k in ("绿", "翘板", "船型", "POWER翘板"))


def match_lift_patch_in_wrist(
    lift_jpeg: bytes,
    wrist_jpeg: bytes,
    lift_uv,
    *,
    lift_bbox_px=None,
    half_size: int | None = None,
    min_score: float | None = None,
) -> dict[str, Any]:
    """用升降台目标邻域在腕图做模板匹配（与颜色无关），求同名点。

    主路径同点校正：VLM 腕点若漂到夹爪，用此匹配点替换。
    优先用 lift bbox 裁剪；搜索区排除腕图底部夹爪带；灰度+边缘双通道；峰比抑假峰。
    """
    half = int(
        half_size
        if half_size is not None
        else float(os.environ.get("ACT_STEREO_PATCH_HALF_PX", "48"))
    )
    thr = float(
        min_score
        if min_score is not None
        else float(os.environ.get("ACT_STEREO_PATCH_MIN_SCORE", "0.50"))
    )
    exclude_bottom = float(os.environ.get("ACT_STEREO_PATCH_EXCLUDE_BOTTOM", "0.38"))
    peak_ratio_min = float(os.environ.get("ACT_STEREO_PATCH_PEAK_RATIO", "1.12"))
    lift = cv2.imdecode(np.frombuffer(lift_jpeg, np.uint8), cv2.IMREAD_COLOR)
    wrist = cv2.imdecode(np.frombuffer(wrist_jpeg, np.uint8), cv2.IMREAD_COLOR)
    if lift is None or wrist is None or lift_uv is None or len(lift_uv) < 2:
        return {"ok": False, "reason": "bad_image_or_uv"}
    lh, lw = lift.shape[:2]
    wh, ww = wrist.shape[:2]
    search_h = max(32, int(round(wh * (1.0 - max(0.0, min(0.7, exclude_bottom))))))
    u, v = int(round(float(lift_uv[0]))), int(round(float(lift_uv[1])))
    if lift_bbox_px is not None and len(lift_bbox_px) == 4:
        x0 = max(0, int(round(float(lift_bbox_px[0]))))
        y0 = max(0, int(round(float(lift_bbox_px[1]))))
        x1 = min(lw, int(round(float(lift_bbox_px[2]))))
        y1 = min(lh, int(round(float(lift_bbox_px[3]))))
        # bbox 过小则扩到 half
        if (x1 - x0) < 16 or (y1 - y0) < 16:
            x0, y0 = max(0, u - half), max(0, v - half)
            x1, y1 = min(lw, u + half), min(lh, v + half)
    else:
        x0, y0 = max(0, u - half), max(0, v - half)
        x1, y1 = min(lw, u + half), min(lh, v + half)
    patch = lift[y0:y1, x0:x1]
    if patch.shape[0] < 12 or patch.shape[1] < 12:
        return {"ok": False, "reason": "patch_too_small", "roi": [x0, y0, x1, y1]}
    if patch.shape[0] >= search_h or patch.shape[1] >= ww:
        scale = min((search_h - 4) / patch.shape[0], (ww - 4) / patch.shape[1], 1.0)
        if scale < 0.99:
            patch = cv2.resize(
                patch,
                (max(12, int(patch.shape[1] * scale)), max(12, int(patch.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
    gray_w_full = cv2.cvtColor(wrist, cv2.COLOR_BGR2GRAY)
    gray_w = gray_w_full[:search_h, :]
    gray_p = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    edge_w = cv2.Canny(gray_w, 60, 160)
    edge_p = cv2.Canny(gray_p, 60, 160)
    best = {
        "score": -1.0,
        "second": -1.0,
        "uv": None,
        "scale": 1.0,
        "channel": "gray",
    }

    def _peak_second(res: np.ndarray) -> tuple[float, float, tuple[int, int]]:
        _min_v, max_v, _min_l, max_l = cv2.minMaxLoc(res)
        res2 = res.copy()
        # 抑制主峰邻域后再取次峰
        yy, xx = int(max_l[1]), int(max_l[0])
        rad = 12
        y0s, y1s = max(0, yy - rad), min(res2.shape[0], yy + rad + 1)
        x0s, x1s = max(0, xx - rad), min(res2.shape[1], xx + rad + 1)
        res2[y0s:y1s, x0s:x1s] = -1.0
        _m2, second_v, _ml2, _ = cv2.minMaxLoc(res2)
        return float(max_v), float(second_v), (int(max_l[0]), int(max_l[1]))

    for channel, src_w, src_p in (
        ("edge", edge_w, edge_p),
        ("gray", gray_w, gray_p),
    ):
        for scale in (1.0, 0.85, 0.7, 1.15, 1.35, 0.55):
            tw = max(12, int(src_p.shape[1] * scale))
            th = max(12, int(src_p.shape[0] * scale))
            if tw >= ww or th >= search_h:
                continue
            tmpl = cv2.resize(src_p, (tw, th), interpolation=cv2.INTER_AREA)
            if channel == "edge" and float(tmpl.mean()) < 2.0:
                continue
            res = cv2.matchTemplate(src_w, tmpl, cv2.TM_CCOEFF_NORMED)
            max_v, second_v, max_l = _peak_second(res)
            # 边缘通道略放宽门槛（结构峰通常低于灰度）
            eff = max_v if channel == "gray" else max_v * 1.05
            if eff > best["score"]:
                best.update(
                    {
                        "score": float(max_v),
                        "second": float(second_v),
                        "uv": [float(max_l[0] + tw * 0.5), float(max_l[1] + th * 0.5)],
                        "box": [float(max_l[0]), float(max_l[1]), float(max_l[0] + tw), float(max_l[1] + th)],
                        "scale": scale,
                        "channel": channel,
                        "eff": float(eff),
                    }
                )
    ratio = (
        float(best["score"]) / max(float(best["second"]), 1e-6)
        if best["uv"] is not None
        else 0.0
    )
    rel = _frac_in_roi(u, v, [x0, y0, x1, y1])
    template_uv = (
        _map_frac_to_box(rel, best["box"]) if best.get("box") is not None else None
    )
    template_ok = (
        template_uv is not None
        and float(best["score"]) >= thr
        and ratio >= peak_ratio_min
    )
    if template_ok:
        return {
            "ok": True,
            "score": best["score"],
            "second": best["second"],
            "peak_ratio": ratio,
            "threshold": thr,
            "scale": best["scale"],
            "channel": best["channel"],
            "method": "template",
            "wrist_uv": template_uv,
            "wrist_bbox": [int(v) for v in best["box"]],
            "patch_roi": [x0, y0, x1, y1],
            "search_h": search_h,
        }

    # 模板歧义/低分：ORB 特征 + 单应；必要时扩大上下文再试
    orb_try = os.environ.get("ACT_STEREO_ORB_FALLBACK", "1").strip() not in {
        "0",
        "off",
        "false",
        "no",
    }
    if orb_try:
        ctx = int(float(os.environ.get("ACT_STEREO_ORB_CONTEXT_PAD", "70")))
        orb_attempts = [
            (gray_p, float(u - x0), float(v - y0), [x0, y0, x1, y1]),
        ]
        if ctx > 0:
            xa = max(0, u - ctx)
            ya = max(0, v - ctx)
            xb = min(lw, u + ctx)
            yb = min(lh, v + ctx)
            big = lift[ya:yb, xa:xb]
            if big.shape[0] >= 24 and big.shape[1] >= 24:
                orb_attempts.append(
                    (
                        cv2.cvtColor(big, cv2.COLOR_BGR2GRAY),
                        float(u - xa),
                        float(v - ya),
                        [xa, ya, xb, yb],
                    )
                )
        for g_patch, pu, pv, roi in orb_attempts:
            orb = match_lift_orb_in_wrist(
                g_patch,
                gray_w,
                lift_uv_in_patch=(pu, pv),
                search_h=search_h,
            )
            if orb.get("ok"):
                orb_uv = orb.get("wrist_uv")
                if (
                    template_uv is not None
                    and orb_uv is not None
                    and float(best["score"]) >= thr
                ):
                    dist = (
                        (float(orb_uv[0]) - template_uv[0]) ** 2
                        + (float(orb_uv[1]) - template_uv[1]) ** 2
                    ) ** 0.5
                    if dist > 20.0:
                        # 单应把点甩出翘板时，改回匹配框里的同一相对位置（上半正中，不去角）
                        orb = {
                            "ok": True,
                            "method": "template",
                            "score": float(best["score"]),
                            "wrist_uv": template_uv,
                            "wrist_bbox": [int(v) for v in best["box"]],
                            "kept": "template_rel",
                            "orb_rejected_dist_px": round(dist, 1),
                        }
                orb["patch_roi"] = roi
                orb["template_score"] = best["score"]
                orb["template_reason"] = (
                    "ambiguous_peak"
                    if best["uv"] is not None and float(best["score"]) >= thr
                    else "low_score"
                )
                return orb

    if best["uv"] is None or float(best["score"]) < thr:
        return {
            "ok": False,
            "reason": "low_score",
            "score": best["score"],
            "threshold": thr,
            "patch_roi": [x0, y0, x1, y1],
            "search_h": search_h,
            "channel": best.get("channel"),
        }
    return {
        "ok": False,
        "reason": "ambiguous_peak",
        "score": best["score"],
        "second": best["second"],
        "peak_ratio": ratio,
        "peak_ratio_min": peak_ratio_min,
        "wrist_uv_candidate": [round(best["uv"][0], 1), round(best["uv"][1], 1)],
        "patch_roi": [x0, y0, x1, y1],
        "search_h": search_h,
        "channel": best["channel"],
    }


def match_lift_orb_in_wrist(
    gray_patch: np.ndarray,
    gray_wrist_roi: np.ndarray,
    *,
    lift_uv_in_patch: tuple[float, float],
    search_h: int,
) -> dict[str, Any]:
    """ORB+RANSAC 单应将升降补丁内瞄准点映到腕图搜索区。"""
    min_inliers = int(float(os.environ.get("ACT_STEREO_ORB_MIN_INLIERS", "6")))
    orb = cv2.ORB_create(nfeatures=int(float(os.environ.get("ACT_STEREO_ORB_NFEATURES", "1200"))))
    kp1, des1 = orb.detectAndCompute(gray_patch, None)
    kp2, des2 = orb.detectAndCompute(gray_wrist_roi, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return {"ok": False, "reason": "orb_no_descriptors"}
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    try:
        pairs = matcher.knnMatch(des1, des2, k=2)
    except cv2.error:
        return {"ok": False, "reason": "orb_match_fail"}
    good: list[cv2.DMatch] = []
    for pair in pairs:
        if len(pair) < 2:
            continue
        m, n = pair[0], pair[1]
        if m.distance < 0.78 * n.distance:
            good.append(m)
    if len(good) < min_inliers:
        return {
            "ok": False,
            "reason": "orb_few_matches",
            "n_good": len(good),
            "min_inliers": min_inliers,
        }
    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None or mask is None:
        return {"ok": False, "reason": "orb_no_homography", "n_good": len(good)}
    inliers = int(mask.ravel().sum())
    if inliers < min_inliers:
        return {
            "ok": False,
            "reason": "orb_few_inliers",
            "n_good": len(good),
            "inliers": inliers,
            "min_inliers": min_inliers,
        }
    pu, pv = float(lift_uv_in_patch[0]), float(lift_uv_in_patch[1])
    ph, pw = gray_patch.shape[:2]
    if not (0 <= pu < pw and 0 <= pv < ph):
        pu, pv = pw * 0.5, ph * 0.5
    # 不用单应把瞄准点投到补丁外的角上：落在内点包络的内区，相对位置与升降图一致
    inlier_dst = dst[mask.ravel().astype(bool)].reshape(-1, 2)
    if len(inlier_dst) >= 3:
        min_xy = inlier_dst.min(axis=0)
        max_xy = inlier_dst.max(axis=0)
        span = np.maximum(max_xy - min_xy, 1.0)
        rel_u = float(np.clip(pu / max(pw, 1), 0.28, 0.72))
        rel_v = float(np.clip(pv / max(ph, 1), 0.28, 0.72))
        inner0 = min_xy + 0.15 * span
        inner1 = max_xy - 0.15 * span
        wu = float(inner0[0] + rel_u * (inner1[0] - inner0[0]))
        wv = float(inner0[1] + rel_v * (inner1[1] - inner0[1]))
    else:
        pt = H @ np.array([pu, pv, 1.0], dtype=float)
        if abs(float(pt[2])) < 1e-9:
            return {"ok": False, "reason": "orb_bad_proj"}
        wu, wv = float(pt[0] / pt[2]), float(pt[1] / pt[2])
    wh, ww = gray_wrist_roi.shape[:2]
    if not (0 <= wu < ww and 0 <= wv < min(wh, search_h)):
        return {
            "ok": False,
            "reason": "orb_out_of_search",
            "wrist_uv_candidate": [round(wu, 1), round(wv, 1)],
            "inliers": inliers,
        }
    return {
        "ok": True,
        "method": "orb",
        "score": float(inliers) / max(len(good), 1),
        "inliers": inliers,
        "n_good": len(good),
        "wrist_uv": [round(wu, 1), round(wv, 1)],
        "search_h": search_h,
    }


def refine_wrist_uv_by_lift_patch(
    lift_jpeg: bytes,
    wrist_jpeg: bytes,
    pair: dict[str, Any],
) -> dict[str, Any]:
    """升降台补丁→腕图几何对应；与 VLM 腕点偏差大则替换（防标到夹爪）。

    无腕种子（lift_geom 模式）时：匹配成功则直接写入腕点。
    """
    out = dict(pair)
    lift = dict(pair.get("lift") or {})
    wrist = dict(pair.get("wrist") or {})
    lift_uv = lift.get("pixel_center")
    if lift_uv is None:
        out["lift_to_wrist_match"] = {"ok": False, "reason": "no_lift_uv"}
        return out
    match = match_lift_patch_in_wrist(
        lift_jpeg,
        wrist_jpeg,
        lift_uv,
        lift_bbox_px=lift.get("bbox_px"),
    )
    out["lift_to_wrist_match"] = match
    if not match.get("ok"):
        return out
    matched = list(match["wrist_uv"])
    replace_px = float(os.environ.get("ACT_STEREO_MATCH_REPLACE_PX", "36"))
    vlm = wrist.get("pixel_center")
    dist = None
    if vlm is not None and len(vlm) >= 2:
        dist = float(
            ((float(vlm[0]) - matched[0]) ** 2 + (float(vlm[1]) - matched[1]) ** 2) ** 0.5
        )
    match["vlm_wrist_uv"] = None if vlm is None else list(vlm)
    match["vlm_match_dist_px"] = dist
    force = vlm is None or str(wrist.get("point_source") or "") in {"", "none", "pending"}
    if force or dist is None or dist >= replace_px:
        if vlm is not None:
            wrist["pixel_center_vlm"] = list(vlm)
        wrist["pixel_center"] = matched
        tag = "lift_orb" if match.get("method") == "orb" else "lift_patch_match"
        wrist["point_source"] = f"{wrist.get('point_source') or 'geom'}+{tag}"
        if match.get("wrist_bbox"):
            wrist["bbox_px"] = list(match["wrist_bbox"])
        elif match.get("method") == "orb":
            # 用小框标出对应点邻域，便于门禁/标注
            half = 18
            wu, wv = matched
            wrist["bbox_px"] = [
                int(max(0, wu - half)),
                int(max(0, wv - half)),
                int(wu + half),
                int(wv + half),
            ]
        match["applied"] = True
        match["replaced"] = bool(vlm is not None)
        out["method"] = str(pair.get("method") or "stereo_pair_vlm") + (
            "+orb" if match.get("method") == "orb" else "+patch"
        )
    else:
        match["applied"] = False
        match["replaced"] = False
        match["keep_vlm"] = True
    out["lift"] = lift
    out["wrist"] = wrist
    out["lift_to_wrist_match"] = match
    return out


def crop_jpeg_around_uv(
    jpeg: bytes,
    uv,
    *,
    half_size: int = 96,
    out_size: int = 256,
) -> bytes | None:
    """裁剪标记点附近小图，供快速核对模型。"""
    arr = np.frombuffer(jpeg, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or uv is None or len(uv) < 2:
        return None
    h, w = img.shape[:2]
    u, v = int(round(float(uv[0]))), int(round(float(uv[1])))
    x0, y0 = max(0, u - half_size), max(0, v - half_size)
    x1, y1 = min(w, u + half_size), min(h, v + half_size)
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return None
    crop = img[y0:y1, x0:x1].copy()
    # 在裁剪图中心画十字，方便小模型对齐「这个点」
    cu, cv = u - x0, v - y0
    cv2.drawMarker(crop, (cu, cv), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
    crop = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return enc.tobytes() if ok else None


def verify_stereo_landmark(
    lift_jpeg: bytes,
    wrist_jpeg: bytes,
    target: str,
    pair: dict[str, Any],
) -> dict[str, Any]:
    """可选核对（默认关闭：实测 8B 裁剪仍常 >25s，比主识别还慢）。

    仅当 ACT_STEREO_VERIFY=1 时调用；超时/失败一律 skip，不阻塞。
    """
    if os.environ.get("ACT_STEREO_VERIFY", "0").strip() not in {"1", "on", "true", "yes"}:
        return {"ok": True, "skipped": True, "reason": "verify_disabled"}
    url = os.environ.get("VISION_API_URL", "").rstrip("/")
    key = os.environ.get("VISION_API_KEY", "")
    model = os.environ.get(
        "VISION_VERIFY_MODEL",
        os.environ.get("ACT_STEREO_VERIFY_MODEL", "Qwen/Qwen3-VL-8B-Instruct"),
    )
    if not url or not key or not model:
        return {"ok": True, "skipped": True, "reason": "verify_env_missing"}
    endpoint = url if url.endswith("/chat/completions") else f"{url}/chat/completions"
    lift = pair.get("lift") or {}
    wrist = pair.get("wrist") or {}
    lift_crop = crop_jpeg_around_uv(lift_jpeg, lift.get("pixel_center"))
    wrist_crop = crop_jpeg_around_uv(wrist_jpeg, wrist.get("pixel_center"))
    if lift_crop is None or wrist_crop is None:
        return {"ok": False, "reason": "crop_failed", "model": model}
    landmark = pair.get("landmark") or target
    prompt = f"""你是快速核对器。两张裁剪图中心附近有红十字，是双目交会用的点。
用户地标：{target!r}
标注自称：{landmark!r}

判断：两图红十字是否都落在用户地标所指的同一类物体上（不是旁边无关文字/空白/另一控件）。
只输出 JSON：
{{"ok": true/false, "lift_ok": true/false, "wrist_ok": true/false, "on_feature": "实际落在什么上", "reason": "一句"}}"""
    t0 = time.time()
    try:
        raw = _vision_chat(
            endpoint,
            key,
            model,
            prompt,
            lift_crop,
            extra_jpegs=[wrist_crop],
            image_labels=("升降台裁剪", "腕相机裁剪"),
            max_tokens=220,
            detail=os.environ.get("VISION_VERIFY_DETAIL", "low"),
            timeout_s=float(os.environ.get("VISION_VERIFY_TIMEOUT", "8")),
            enable_thinking=False,
        )
    except Exception as exc:
        # 核对失败不阻断测距，记 skipped，交给几何门
        return {
            "ok": True,
            "skipped": True,
            "reason": f"verify_error:{exc}",
            "model": model,
            "elapsed_s": time.time() - t0,
        }
    ok = bool(raw.get("ok")) and bool(raw.get("lift_ok", True)) and bool(
        raw.get("wrist_ok", True)
    )
    return {
        "ok": ok,
        "skipped": False,
        "model": model,
        "raw": raw,
        "on_feature": raw.get("on_feature"),
        "reason": str(raw.get("reason") or ""),
        "elapsed_s": time.time() - t0,
    }


def stereo_soft_gates(
    pair: dict[str, Any],
    *,
    residual_m: float | None = None,
    verify: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """软门禁：尺度、残差、升降→腕补丁对应、核对。"""
    soft_res = float(os.environ.get("ACT_STEREO_SOFT_RESIDUAL_M", "0.025"))
    max_area_ratio = float(os.environ.get("ACT_STEREO_MAX_BBOX_AREA_RATIO", "12"))
    max_wrist_frac = float(os.environ.get("ACT_STEREO_MAX_WRIST_BBOX_FRAC", "0.28"))
    require_patch = os.environ.get("ACT_STEREO_REQUIRE_PATCH_MATCH", "1").strip() in {
        "1",
        "on",
        "true",
        "yes",
    }
    checks: list[dict[str, Any]] = []
    lift = pair.get("lift") or {}
    wrist = pair.get("wrist") or {}

    def _area(det: dict) -> float | None:
        b = det.get("bbox_px")
        if not b or len(b) != 4:
            return None
        return max(1.0, float(b[2] - b[0]) * float(b[3] - b[1]))

    a_l, a_w = _area(lift), _area(wrist)
    if a_l is not None and a_w is not None:
        ratio = max(a_l, a_w) / min(a_l, a_w)
        checks.append(
            {
                "name": "bbox_area_ratio",
                "ok": ratio <= max_area_ratio,
                "value": ratio,
                "threshold": max_area_ratio,
            }
        )
    # 腕框过大常是把整只爪子框进去了
    wb = wrist.get("bbox_px")
    img_wh = pair.get("wrist_wh") or wrist.get("image_wh")
    if wb and len(wb) == 4:
        if img_wh and len(img_wh) >= 2:
            denom = max(1.0, float(img_wh[0]) * float(img_wh[1]))
        else:
            denom = 640.0 * 480.0
        frac = (float(wb[2] - wb[0]) * float(wb[3] - wb[1])) / denom
        checks.append(
            {
                "name": "wrist_bbox_frac",
                "ok": frac <= max_wrist_frac,
                "value": frac,
                "threshold": max_wrist_frac,
            }
        )
    match = pair.get("lift_to_wrist_match") or {}
    wrist_src = str(wrist.get("point_source") or "")
    green_ok = "green_" in wrist_src or bool(
        (wrist.get("green_snap") or {}).get("applied")
    )
    if a_l is not None and a_w is not None and green_ok:
        # 绿框通常远小于升降台框，尺度比不再硬卡
        for c in checks:
            if c.get("name") == "bbox_area_ratio":
                c["ok"] = True
                c["relaxed"] = "green_snap"
    if match:
        ok_match = bool(match.get("ok"))
        # 补丁主路径；若补丁模糊但绿可选路径已纠正腕点，则放行
        gate_ok = ok_match if require_patch else True
        if require_patch and (not ok_match) and green_ok:
            gate_ok = True
        checks.append(
            {
                "name": "lift_patch_match",
                "ok": gate_ok,
                "required": require_patch,
                "score": match.get("score"),
                "replaced": match.get("replaced"),
                "vlm_match_dist_px": match.get("vlm_match_dist_px"),
                "reason": match.get("reason"),
                "green_rescue": bool((not ok_match) and green_ok),
            }
        )
    if residual_m is not None:
        checks.append(
            {
                "name": "soft_residual",
                "ok": float(residual_m) <= soft_res,
                "value_m": float(residual_m),
                "threshold_m": soft_res,
            }
        )
    if verify is not None and not verify.get("skipped"):
        checks.append(
            {
                "name": "verify_model",
                "ok": bool(verify.get("ok")),
                "reason": verify.get("reason"),
                "on_feature": verify.get("on_feature"),
            }
        )
    failed = [c for c in checks if not c.get("ok")]
    return {
        "ok": len(failed) == 0,
        "checks": checks,
        "failed": [c["name"] for c in failed],
    }


def localize_stereo_lift_geom(
    lift_jpeg: bytes,
    wrist_jpeg: bytes,
    target: str,
    *,
    lift_wh: tuple[int, int] = (640, 480),
    wrist_wh: tuple[int, int] = (640, 480),
    intent: str | None = None,
) -> dict[str, Any]:
    """推荐主路径：只对升降台 VLM → 几何映到腕图 → 可选绿 snap → 门禁。

    腕图不进 VLM，避免夹爪误标。
    """
    t0 = time.time()
    raw = _vision_request_lift_landmark(lift_jpeg, target)
    raw = _refine_lift_landmark_crop(lift_jpeg, target, raw, lift_wh)
    lift = _normalize_detection(raw, lift_wh[0], lift_wh[1])
    lift_uv = _uv_norm_to_px(raw.get("uv_norm"), lift_wh[0], lift_wh[1])
    if lift_uv is not None:
        lift["pixel_center"] = lift_uv
        lift["point_source"] = (
            "lift_crop_uv" if raw.get("crop_refine") == "ok" else "lift_uv_norm"
        )
    elif lift.get("pixel_center") is not None:
        lift["point_source"] = "lift_bbox_center"
    landmark = str(raw.get("landmark") or lift.get("label") or target)
    policy = infer_switch_aim_policy(
        target,
        landmark,
        intent=intent,
        on_side=raw.get("on_side"),
        on_feature=str(raw.get("on_feature") or ""),
    )
    # 放大后的 uv 就是瞄准点。不再按松框的 0.42 比例改点，否则十字会离开开关。
    pair: dict[str, Any] = {
        "found": bool(lift.get("found") and lift.get("pixel_center")),
        "landmark": landmark,
        "label": str(raw.get("label") or ""),
        "confidence": float(lift.get("confidence") or 0.0),
        "reason": str(raw.get("reason") or ""),
        "on_side": raw.get("on_side"),
        "on_feature": raw.get("on_feature"),
        "aim_policy": policy,
        "lift": lift,
        "wrist": {
            "found": False,
            "pixel_center": None,
            "bbox_px": None,
            "point_source": "pending",
            "reason": "await_geom",
        },
        "method": "lift_vlm+geom",
        "lift_wh": [int(lift_wh[0]), int(lift_wh[1])],
        "wrist_wh": [int(wrist_wh[0]), int(wrist_wh[1])],
    }
    if pair["found"]:
        pair = refine_wrist_uv_by_lift_patch(lift_jpeg, wrist_jpeg, pair)
        w = pair.get("wrist") or {}
        if w.get("pixel_center") is not None:
            w["found"] = True
            pair["wrist"] = w
            pair["found"] = True
        else:
            pair["found"] = False
            pair["reason"] = (
                f"升降台已定位但腕几何失败: "
                f"{(pair.get('lift_to_wrist_match') or {}).get('reason')}"
            )
    # 可选绿：可纠正/补全腕点（非绿目标默认不开）
    if _should_green_snap(target, landmark):
        # 若几何失败，给腕一个中心种子以便全幅绿搜索
        w = dict(pair.get("wrist") or {})
        if w.get("pixel_center") is None:
            w["pixel_center"] = [wrist_wh[0] * 0.5, wrist_wh[1] * 0.35]
            w["point_source"] = "center_seed"
            pair["wrist"] = w
        pair = refine_stereo_pair_green(
            lift_jpeg,
            wrist_jpeg,
            pair,
            v_frac=float(policy["v_frac"]),
            u_frac=float(policy["u_frac"]),
        )
        w = pair.get("wrist") or {}
        if w.get("pixel_center") is not None and (pair.get("lift") or {}).get("pixel_center"):
            w["found"] = True
            pair["wrist"] = w
            pair["found"] = True
    pair = apply_green_window_centers(pair, lift_jpeg, wrist_jpeg)
    verify = {"ok": True, "skipped": True, "reason": "verify_disabled_lift_geom"}
    gates = stereo_soft_gates(pair, verify=verify)
    accept = bool(
        pair.get("found")
        and (pair.get("lift") or {}).get("pixel_center")
        and (pair.get("wrist") or {}).get("pixel_center")
        and gates.get("ok")
    )
    return {
        "found": bool(pair.get("found")),
        "accept": accept,
        "target": target,
        "aim_policy": policy,
        "pair": pair,
        "verify": verify,
        "gates": gates,
        "raw": raw,
        "lift_uv": (pair.get("lift") or {}).get("pixel_center"),
        "wrist_uv": (pair.get("wrist") or {}).get("pixel_center"),
        "landmark": pair.get("landmark"),
        "method": pair.get("method"),
        "elapsed_s": round(time.time() - t0, 3),
        "mode": "lift_geom",
    }


def localize_stereo_correspondence(
    lift_jpeg: bytes,
    wrist_jpeg: bytes,
    target: str,
    *,
    lift_wh: tuple[int, int] = (640, 480),
    wrist_wh: tuple[int, int] = (640, 480),
    intent: str | None = None,
) -> dict[str, Any]:
    """双目同点定位。默认 lift_geom；ACT_STEREO_MODE=dual_vlm 回退旧双图 VLM。"""
    mode = os.environ.get("ACT_STEREO_MODE", "lift_geom").strip().lower()
    if mode in {"lift_geom", "lift", "geom", "1"}:
        return localize_stereo_lift_geom(
            lift_jpeg,
            wrist_jpeg,
            target,
            lift_wh=lift_wh,
            wrist_wh=wrist_wh,
            intent=intent,
        )
    raw = _vision_request_stereo_pair(lift_jpeg, wrist_jpeg, target)
    pair = _normalize_stereo_pair(
        raw, lift_wh[0], lift_wh[1], wrist_wh[0], wrist_wh[1]
    )
    pair["lift_wh"] = [int(lift_wh[0]), int(lift_wh[1])]
    pair["wrist_wh"] = [int(wrist_wh[0]), int(wrist_wh[1])]
    if raw.get("on_feature"):
        pair["on_feature"] = str(raw.get("on_feature"))
    if raw.get("on_side") is not None:
        pair["on_side"] = raw.get("on_side")
    policy = infer_switch_aim_policy(
        target,
        str(pair.get("landmark") or ""),
        intent=intent,
        on_side=pair.get("on_side") or raw.get("on_side"),
        on_feature=str(pair.get("on_feature") or raw.get("on_feature") or ""),
    )
    pair["aim_policy"] = policy
    # 同点主路径：升降台邻域模板 → 腕图（不依赖绿色）
    if pair.get("found") and os.environ.get("ACT_STEREO_PATCH_MATCH", "1").strip() not in {
        "0",
        "off",
        "false",
        "no",
    }:
        pair = refine_wrist_uv_by_lift_patch(lift_jpeg, wrist_jpeg, pair)
    # 可选：绿色翘板质心/朝 ON（仅绿目标；默认 auto）
    if pair.get("found") and _should_green_snap(target, str(pair.get("landmark") or "")):
        pair = refine_stereo_pair_green(
            lift_jpeg,
            wrist_jpeg,
            pair,
            v_frac=float(policy["v_frac"]),
            u_frac=float(policy["u_frac"]),
        )
    elif pair.get("found") and policy.get("bias"):
        pair = apply_switch_aim_to_pair(pair, policy)
    if pair.get("found"):
        pair = apply_green_window_centers(pair, lift_jpeg, wrist_jpeg)
    verify = {"ok": True, "skipped": True, "reason": "pair_not_found"}
    if pair.get("found"):
        verify = verify_stereo_landmark(lift_jpeg, wrist_jpeg, target, pair)
    gates = stereo_soft_gates(pair, verify=verify)
    accept = bool(pair.get("found") and gates.get("ok") and verify.get("ok"))
    if pair.get("found") and verify.get("skipped"):
        # 核对跳过时只信尺度/补丁门；残差在交会后再检
        accept = bool(pair.get("found") and all(
            c.get("ok") for c in gates.get("checks", []) if c.get("name") != "verify_model"
        ))
    return {
        "found": bool(pair.get("found")),
        "accept": accept,
        "target": target,
        "aim_policy": policy,
        "pair": pair,
        "verify": verify,
        "gates": gates,
        "raw": raw,
        "lift_uv": (pair.get("lift") or {}).get("pixel_center"),
        "wrist_uv": (pair.get("wrist") or {}).get("pixel_center"),
        "landmark": pair.get("landmark"),
        "method": pair.get("method"),
        "mode": "dual_vlm",
    }


def _uv_norm_to_px(uv_norm, width: int, height: int) -> list[float] | None:
    if not isinstance(uv_norm, (list, tuple)) or len(uv_norm) < 2:
        return None
    if isinstance(uv_norm[0], bool) or isinstance(uv_norm[1], bool):
        return None
    try:
        u_n, v_n = float(uv_norm[0]), float(uv_norm[1])
    except (TypeError, ValueError, OverflowError):
        return None
    if not (
        np.isfinite([u_n, v_n]).all()
        and 0.0 <= u_n <= 1000.0
        and 0.0 <= v_n <= 1000.0
    ):
        return None
    return [round(u_n * width / 1000.0, 1), round(v_n * height / 1000.0, 1)]


def _normalize_stereo_pair(
    raw: dict[str, Any],
    lift_width: int,
    lift_height: int,
    wrist_width: int,
    wrist_height: int,
) -> dict[str, Any]:
    """把双图对应 JSON 拆成 lift/wrist 两个 detection。优先用 uv_norm 点。"""
    confidence_raw = raw.get("confidence", 0.0)
    confidence_valid = not isinstance(confidence_raw, bool)
    try:
        confidence = float(confidence_raw) if confidence_valid else 0.0
    except (TypeError, ValueError, OverflowError):
        confidence = 0.0
        confidence_valid = False
    confidence_valid = confidence_valid and np.isfinite(confidence) and 0.0 <= confidence <= 1.0
    base = {
        "found": raw.get("found") is True and confidence_valid,
        "label": str(raw.get("label", "")),
        "confidence": confidence,
        "reason": str(raw.get("reason", "")) or (
            "双目置信度无效" if raw.get("found") is True and not confidence_valid else ""
        ),
        "landmark": str(raw.get("landmark") or ""),
    }
    lift = _normalize_detection(
        {**base, "bbox_norm": raw.get("lift_bbox_norm")},
        lift_width,
        lift_height,
    )
    wrist = _normalize_detection(
        {**base, "bbox_norm": raw.get("wrist_bbox_norm")},
        wrist_width,
        wrist_height,
    )
    lift_uv = _uv_norm_to_px(raw.get("lift_uv_norm"), lift_width, lift_height)
    wrist_uv = _uv_norm_to_px(raw.get("wrist_uv_norm"), wrist_width, wrist_height)
    if lift_uv is not None:
        lift["pixel_center"] = lift_uv
        lift["point_source"] = "uv_norm"
    elif lift.get("pixel_center") is not None:
        lift["point_source"] = "bbox_center"
    if wrist_uv is not None:
        wrist["pixel_center"] = wrist_uv
        wrist["point_source"] = "uv_norm"
    elif wrist.get("pixel_center") is not None:
        wrist["point_source"] = "bbox_center"
    ok = bool(
        lift.get("found")
        and wrist.get("found")
        and lift.get("pixel_center") is not None
        and wrist.get("pixel_center") is not None
    )
    if not ok and base["found"]:
        reason = "双图对应不完整："
        if not lift.get("found") or lift.get("pixel_center") is None:
            reason += f"升降台[{lift.get('reason')}]; "
        if not wrist.get("found") or wrist.get("pixel_center") is None:
            reason += f"腕相机[{wrist.get('reason')}]"
        lift["found"] = False
        wrist["found"] = False
        lift["reason"] = reason
        wrist["reason"] = reason
    return {
        "found": ok,
        "landmark": base["landmark"],
        "label": base["label"],
        "confidence": confidence,
        "reason": base["reason"],
        "lift": lift,
        "wrist": wrist,
        "method": "stereo_pair_vlm",
    }


def _normalize_knob_column(
    raw: dict[str, Any], width: int, height: int, *, min_sep_px: float = 20.0
) -> dict[str, Any]:
    """把旋钮列 JSON 规范成按从上到下的检测列表，并检查相邻中心是否分开。"""
    if not isinstance(raw, dict) or raw.get("found") is not True:
        return {
            "found": False,
            "knobs": [],
            "reason": str(raw.get("reason") or "未得到旋钮列")
            if isinstance(raw, dict)
            else "旋钮列响应格式无效",
        }
    knobs_raw = raw.get("knobs")
    if not isinstance(knobs_raw, list) or not knobs_raw:
        return {
            "found": False,
            "knobs": [],
            "reason": str(raw.get("reason") or "未得到有效旋钮列"),
        }
    normalized = []
    for item in knobs_raw:
        if not isinstance(item, dict):
            continue
        piece = _normalize_detection(
            {
                "found": True,
                "label": str(item.get("label_zh") or item.get("label_en") or ""),
                "confidence": item.get("confidence", 0.0),
                "bbox_norm": item.get("bbox_norm"),
                "reason": str(raw.get("reason") or ""),
            },
            width,
            height,
        )
        if not piece.get("found"):
            continue
        piece["label_en"] = str(item.get("label_en") or "")
        piece["label_zh"] = str(item.get("label_zh") or "")
        normalized.append(piece)
    if not normalized:
        return {"found": False, "knobs": [], "reason": "旋钮框全部无效"}
    normalized.sort(key=lambda k: (k.get("pixel_center") or [0, 0])[1])
    for idx, knob in enumerate(normalized, start=1):
        knob["order"] = idx
    for prev, cur in zip(normalized, normalized[1:]):
        dist = abs(float(cur["pixel_center"][1]) - float(prev["pixel_center"][1]))
        if dist < min_sep_px:
            return {
                "found": False,
                "knobs": normalized,
                "reason": f"相邻旋钮中心垂直距仅 {dist:.1f}px，列检测不可靠",
            }
    return {
        "found": True,
        "knobs": normalized,
        "reason": str(raw.get("reason") or ""),
    }


def _match_knob_in_column(target: str, column: dict[str, Any]) -> dict[str, Any] | None:
    """按印刷字 / 中文名 / 电压列上下顺序，从旋钮列里挑一颗。"""
    if not column.get("found"):
        return None
    knobs = column.get("knobs") or []
    if not knobs:
        return None
    text = (target or "").upper()
    # 印刷字优先
    for knob in knobs:
        en = str(knob.get("label_en") or "").upper()
        zh = str(knob.get("label_zh") or "")
        if en and en in text:
            return knob
        if zh and (zh in target or target in zh):
            return knob
    # 电压粗/细：取电压相关的最上/第二；若无标签则整列第1/第2
    voltage_like = [
        k
        for k in knobs
        if "VOLTAGE" in str(k.get("label_en") or "").upper() or "电压" in str(k.get("label_zh") or "")
    ]
    pool = voltage_like or knobs
    if "粗调" in target or "COARSE" in text:
        return pool[0]
    if "细调" in target or "FINE" in text:
        return pool[1] if len(pool) > 1 else None
    if "电流" in target or "CURRENT" in text:
        current_like = [
            k
            for k in knobs
            if "CURRENT" in str(k.get("label_en") or "").upper() or "电流" in str(k.get("label_zh") or "")
        ]
        pool = current_like or (knobs[2:] if len(knobs) >= 4 else knobs)
        if "粗调" in target or "COARSE" in text:
            return pool[0] if pool else None
        if "细调" in target or "FINE" in text:
            return pool[1] if len(pool) > 1 else None
    return None


def _project_to_table(pixel_center: list[float], config_path: Path) -> dict[str, Any] | None:
    if not config_path.exists():
        return None
    config = json.loads(config_path.read_text(encoding="utf-8"))
    matrix = np.asarray(config.get("homography_image_to_base_mm"), dtype=float)
    if matrix.shape != (3, 3):
        raise ValueError(f"标定文件 {config_path} 缺少 3x3 homography_image_to_base_mm")
    u, v = pixel_center
    mapped = matrix @ np.array([u, v, 1.0])
    if abs(mapped[2]) < 1e-9:
        raise ValueError("投影结果无效")
    x, y = mapped[:2] / mapped[2]
    return {
        "target_base_mm": [round(float(x), 1), round(float(y), 1)],
        "table_z_mm": float(config.get("table_z_mm", 0.0)),
        "safe_observation_height_mm": float(config.get("safe_observation_height_mm", 180.0)),
        "note": "仅为观察位建议；尚未计算关节轨迹，也未发送任何动作。",
    }


def _annotate(jpeg: bytes, detection: dict[str, Any], output: Path) -> None:
    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return
    if detection.get("bbox_px"):
        x1, y1, x2, y2 = detection["bbox_px"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, detection.get("label", "target"), (x1, max(25, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imwrite(str(output), frame)


def main() -> int:
    parser = argparse.ArgumentParser(description="升降台相机通用目标定位与观察位 dry-run")
    parser.add_argument("target", help="例如：电光效应实验仪")
    parser.add_argument(
        "--device",
        default=os.environ.get(
            "LIFT_CAMERA_DEVICE",
            "/dev/v4l/by-id/usb-170428-_Integrated_Webcam_HD-video-index0",
        ),
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--workspace-config", type=Path, default=Path.home() / ".config/alohamini/lift_workspace.json")
    parser.add_argument("--output", type=Path, default=Path("/tmp/alohamini_target_plan.json"))
    parser.add_argument("--annotated", type=Path, default=Path("/tmp/alohamini_target_detection.jpg"))
    args = parser.parse_args()

    try:
        jpeg = capture_jpeg(args.device, args.width, args.height)
        print(f"camera-ok device={args.device} bytes={len(jpeg)}", file=sys.stderr)
        detection = _normalize_detection(_vision_request(jpeg, args.target), args.width, args.height)
        plan: dict[str, Any] = {
            "target_query": args.target,
            "camera": "lift",
            "timestamp": time.time(),
            "detection": detection,
            "observation_pose_proposal": None,
            "actuation_enabled": False,
        }
        if detection["found"] and detection["confidence"] >= 0.70:
            plan["observation_pose_proposal"] = _project_to_table(detection["pixel_center"], args.workspace_config)
        elif detection["found"]:
            plan["status"] = "目标候选置信度不足；不生成观察位"
        else:
            plan["status"] = "未找到目标；不生成观察位"
        _annotate(jpeg, detection, args.annotated)
        args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        print(f"annotated-frame={args.annotated}", file=sys.stderr)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
