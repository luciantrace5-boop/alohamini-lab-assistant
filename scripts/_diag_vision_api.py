#!/usr/bin/env python3
"""诊断 SiliconFlow 视觉 API：环境变量、耗时、thinking、双图。"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

IN = Path("/tmp/stereo_pair_now")


def _env() -> None:
    keys = [
        "VISION_API_URL",
        "VISION_MODEL",
        "VISION_STEREO_MODEL",
        "VISION_IMAGE_DETAIL",
        "VISION_STEREO_DETAIL",
        "VISION_API_TIMEOUT",
        "VISION_STEREO_TIMEOUT",
        "VISION_STEREO_MAX_SIDE",
        "VISION_STEREO_JPEG_QUALITY",
        "VISION_STEREO_MAX_TOKENS",
        "LAB_QA_ENABLE_THINKING",
    ]
    print("=== env ===")
    for k in keys:
        v = os.environ.get(k)
        if k.endswith("KEY"):
            continue
        print(f"{k}={v!r}")
    print(f"VISION_API_KEY set={bool(os.environ.get('VISION_API_KEY'))}")


def _endpoint() -> str:
    url = os.environ["VISION_API_URL"].rstrip("/")
    return url if url.endswith("/chat/completions") else f"{url}/chat/completions"


def _small_jpeg(path: Path, side: int = 256, quality: int = 60) -> bytes:
    arr = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    scale = min(1.0, side / max(h, w))
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return enc.tobytes()


def _post(payload: dict, timeout: float) -> tuple[float, dict | str]:
    req = urllib.request.Request(
        _endpoint(),
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {os.environ['VISION_API_KEY']}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return time.time() - t0, data
    except Exception as exc:
        return time.time() - t0, f"{type(exc).__name__}: {exc}"


def main() -> int:
    _env()
    wrist = IN / "wrist_raw.jpg"
    lift = IN / "lift_raw.jpg"
    if not wrist.exists() or not lift.exists():
        print("missing raw jpgs in", IN)
        return 2

    model = os.environ.get("VISION_STEREO_MODEL") or os.environ.get("VISION_MODEL")
    print(f"\n=== model under test: {model} ===")

    img1 = _small_jpeg(wrist, 256, 60)
    img2 = _small_jpeg(lift, 256, 60)
    b64_1 = base64.b64encode(img1).decode()
    b64_2 = base64.b64encode(img2).decode()
    print(f"payload jpeg bytes: {len(img1)} / {len(img2)}")

    base_msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": '只输出 JSON：{"ok":true}'},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64_1}", "detail": "low"},
            },
        ],
    }

    print("\n=== A) 单图小请求 × thinking 变体 ===")
    for think in ("omit", False, True):
        payload = {
            "model": model,
            "temperature": 0,
            "max_tokens": 40,
            "stream": False,
            "messages": [base_msg],
        }
        if think != "omit":
            payload["enable_thinking"] = think
        dt, out = _post(payload, 60)
        if isinstance(out, str):
            print(f"  thinking={think!r:8} {dt:5.1f}s FAIL {out}")
            continue
        msg = out["choices"][0]["message"]
        usage = out.get("usage") or {}
        print(
            f"  thinking={think!r:8} {dt:5.1f}s OK "
            f"content={str(msg.get('content'))[:60]!r} "
            f"usage={usage}"
        )

    print("\n=== B) 双图 + 短 stereo prompt（接近生产） ===")
    stereo_prompt = (
        "双目对应。图1升降台图2腕。地标：绿色POWER翘板塑料本体中心。"
        '只输出JSON：{"found":true,"lift_uv_norm":[u,v],"wrist_uv_norm":[u,v]}'
    )
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 280,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": stereo_prompt},
                    {"type": "text", "text": "图1升降台"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64_2}",
                            "detail": "low",
                        },
                    },
                    {"type": "text", "text": "图2腕相机"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64_1}",
                            "detail": "low",
                        },
                    },
                ],
            }
        ],
    }
    dt, out = _post(payload, 120)
    if isinstance(out, str):
        print(f"  {dt:5.1f}s FAIL {out}")
    else:
        msg = out["choices"][0]["message"]
        usage = out.get("usage") or {}
        print(
            f"  {dt:5.1f}s OK content={str(msg.get('content'))[:120]!r} usage={usage}"
        )

    print("\n=== C) 走项目 _vision_request_stereo_pair ===")
    import sys

    ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(ROOT))
    from lift_target_observer import _vision_request_stereo_pair, _normalize_stereo_pair

    t0 = time.time()
    try:
        raw = _vision_request_stereo_pair(
            lift.read_bytes(), wrist.read_bytes(), "绿色POWER翘板塑料本体中心"
        )
        pair = _normalize_stereo_pair(raw, 640, 480, 640, 480)
        print(
            f"  {time.time()-t0:.1f}s OK found={pair.get('found')} "
            f"uv={pair['lift'].get('pixel_center')}/{pair['wrist'].get('pixel_center')}"
        )
    except Exception as exc:
        print(f"  {time.time()-t0:.1f}s FAIL {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
