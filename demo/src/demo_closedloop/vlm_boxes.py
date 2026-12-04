"""Ask the configured vision API for the oscilloscope box in a local frame.

Runs on the Pi (or anywhere with the vision env file) using only the standard
library, so it cannot disturb the robot's Python environment.

Why this script exists: the calibration needs the *same* detector the demo will
use.  Hand-rolled thresholding failed on bright benches and the wall, so the box
comes from the vision model; the runtime tracker is a separate, later decision.

Usage:
    python3 vlm_boxes.py frame1.jpg frame2.jpg ...
Env:
    VISION_API_URL / VISION_API_KEY / VISION_MODEL, or ~/.config/alohamini/vision.env
"""

from __future__ import annotations

import base64
import json
import os
import sys
import urllib.request
from pathlib import Path

PROMPT = (
    "Locate the oscilloscope in this image. "
    "Reply with JSON only: {\"found\": true|false, \"confidence\": 0..1, "
    "\"bbox\": [x1,y1,x2,y2]} where bbox uses 0-1000 normalized coordinates "
    "with the origin at the top-left.  If there is no oscilloscope, "
    "return {\"found\": false}."
)


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def call_vision(jpeg: bytes, timeout_s: float | None = None) -> dict:
    url = os.environ.get("VISION_API_URL", "").rstrip("/")
    key = os.environ.get("VISION_API_KEY", "")
    model = os.environ.get("VISION_MODEL", "")
    if not url or not key:
        raise SystemExit("VISION_API_URL / VISION_API_KEY not set")
    b64 = base64.b64encode(jpeg).decode("ascii")
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"}},
            ],
        }],
    }
    req = urllib.request.Request(
        f"{url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    # 120 s (the old default) is far too patient: successful calls return in
    # 3-25 s, so a slow request just parks the robot for two minutes and the
    # search appears frozen (measured 2026-12-04 PM: 10-20 s per heading, one
    # wait over 100 s).  Fail fast and let the caller decide: during the sweep a
    # slow call is simply "no answer here", while the final confirmation can
    # afford to wait.
    if timeout_s is None:
        timeout_s = float(os.environ.get("VISION_API_TIMEOUT", "25"))
    with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    text = body["choices"][0]["message"]["content"]
    # The endpoint is not schema-stable: it returns {"bbox":..}, {"bbox_2d":..},
    # or a bare [x1,y1,x2,y2].  Accept all three rather than trusting a format.
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start:end + 1])
    a0, a1 = text.find("["), text.rfind("]")
    if a0 >= 0 and a1 > a0:
        try:
            box = json.loads(text[a0:a1 + 1])
        except json.JSONDecodeError:
            box = None
        if isinstance(box, list) and len(box) == 4:
            return {"bbox": box}
    raise SystemExit(f"no usable box in reply: {text[:200]}")


def main(argv: list[str]) -> int:
    load_env(Path.home() / ".config/alohamini/vision.env")
    if not argv:
        raise SystemExit(__doc__)
    for name in argv:
        p = Path(name)
        try:
            out = call_vision(p.read_bytes())
        except Exception as exc:                                  # noqa: BLE001
            print(f"{p.name}\tERROR\t{exc}")
            continue
        box = out.get("bbox") or out.get("bbox_2d") or out.get("box")
        if not box or len(box) != 4:
            if not out.get("found"):
                print(f"{p.name}\tNOT_FOUND\t{json.dumps(out, ensure_ascii=False)[:120]}")
            else:
                print(f"{p.name}\tNO_BBOX\t{json.dumps(out, ensure_ascii=False)[:200]}")
            continue
        x1, y1, x2, y2 = (float(v) for v in box)
        print(f"{p.name}\tFOUND\tconf={out.get('confidence')}\t"
              f"norm=[{x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}]\t"
              f"px=[{x1*0.64:.0f},{y1*0.48:.0f},{x2*0.64:.0f},{y2*0.48:.0f}]\t"
              f"w_px={(x2-x1)*0.64:.0f}\th_px={(y2-y1)*0.48:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
