#!/usr/bin/env python3
"""Offline photo detection. No camera, motor, chat API, or automatic downloads."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import statistics
import time
from typing import Any

from evaluate_detections import _box, _number
from import_labelme import _image_size


TARGET = "示波器"
PROMPT = "oscilloscope."
CONFIG_PATH = Path(__file__).resolve().parent / "config" / "instruments.json"


def load_targets(path: Path) -> dict[str, list[str]]:
    """Read instrument classes; each class maps to the prompts used for it."""
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict) or not config:
        raise ValueError("instrument config must be a non-empty JSON object")
    classes: dict[str, list[str]] = {}
    for name, prompts in config.items():
        if not isinstance(name, str) or not isinstance(prompts, list) or not prompts:
            raise ValueError("invalid instrument class entry")
        cleaned = []
        for prompt in prompts:
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("invalid prompt for instrument class")
            cleaned.append(prompt.strip())
        classes[name] = cleaned
    return classes


@dataclass(frozen=True)
class Photo:
    case_id: str
    data: bytes
    sha256: str
    width: int
    height: int


def load_photos(directory: Path) -> list[Photo]:
    """Use the same dimensions/orientation rules as the annotation importer."""
    if not directory.is_dir():
        raise ValueError("照片目录不存在")
    paths = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise ValueError("目录中没有 JPEG/PNG 照片")
    photos, ids, digests = [], set(), set()
    for path in paths:
        data = path.read_bytes()
        width, height = _image_size(data)
        digest = hashlib.sha256(data).hexdigest()
        if path.stem in ids or digest in digests:
            raise ValueError("样本文件名或照片内容重复，不能作为独立样本")
        photos.append(Photo(path.stem, data, digest, width, height))
        ids.add(path.stem)
        digests.add(digest)
    return photos


def detection_from_candidates(candidates: Any, width: int, height: int, *, target: str = TARGET) -> dict[str, Any]:
    """Expose all proposals; the top box is for the existing single-box scorer only."""
    if not isinstance(candidates, list):
        raise ValueError("candidates must be a list")
    checked = []
    for item in candidates:
        if not isinstance(item, dict):
            raise ValueError("candidate must be an object")
        checked.append({
            "bbox_px": _box(item.get("bbox_px"), width, height),
            "confidence": _number(item.get("confidence"), "confidence", 0, 1),
        })
    checked.sort(key=lambda item: item["confidence"], reverse=True)
    best = checked[0] if checked else None
    return {
        "query": target, "label": target, "found": best is not None,
        "confidence": best["confidence"] if best else 0.0,
        "bbox_px": best["bbox_px"] if best else None,
        "camera": "offline_photo", "candidates": checked,
        "multiple_proposals": len(checked) > 1,
        "selection_policy": "highest_score_for_offline_evaluation_only",
        "actionable": False,
    }


class GroundingDinoDetector:
    """One model instance reused across photos; weights must already be local."""

    def __init__(self, model_dir: Path, *, device: str = "cpu", threshold: float = 0.3,
                 target: str = TARGET, prompts: list[str] | None = None):
        self.threshold = _number(threshold, "threshold", 0, 1)
        self.target = target
        self.prompts = [PROMPT] if prompts is None else list(prompts)
        if not self.prompts:
            raise ValueError("prompts must not be empty")
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda")
        if not model_dir.is_dir():
            raise ValueError("模型目录不存在；请先单独下载官方模型")
        # Lazy optional dependencies keep the old robot entry points unchanged.
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = device
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; choose CPU explicitly or fix the environment")
        location = str(model_dir.resolve())
        self.processor = AutoProcessor.from_pretrained(
            location, local_files_only=True, trust_remote_code=False,
        )
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            location, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        ).to(device).eval()
        # The score keyword moved between transformers releases: 4.x uses
        # box_threshold, 5.x renamed it to threshold. Pick whichever exists.
        import inspect
        parameters = inspect.signature(self.processor.post_process_grounded_object_detection).parameters
        self._score_kw = "threshold" if "threshold" in parameters else "box_threshold"
        self.calls = 0

    def detect(self, photo: Photo) -> list[dict[str, Any]]:
        from PIL import Image

        with Image.open(BytesIO(photo.data)) as source:
            image = source.convert("RGB")
        try:
            candidates: list[dict[str, Any]] = []
            for prompt in self.prompts:
                candidates.extend(self._detect_prompt(image, prompt, photo))
        finally:
            image.close()
        candidates.sort(key=lambda item: item["confidence"], reverse=True)
        return candidates

    def _detect_prompt(self, image: Any, prompt: str, photo: Photo) -> list[dict[str, Any]]:
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        self.calls += 1
        result = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, **{self._score_kw: self.threshold, "text_threshold": 0.25,
                                          "target_sizes": [(photo.height, photo.width)]},
        )[0]
        boxes, scores = result["boxes"].tolist(), result["scores"].tolist()
        # Older releases call the field labels, newer ones text_labels.
        labels = result["text_labels"] if "text_labels" in result else result["labels"]
        # transformers 5.x keeps one empty label when no box survives the threshold.
        if not boxes:
            return []
        if not len(boxes) == len(scores) == len(labels):
            raise ValueError("inconsistent detector output lengths")
        candidates = []
        for box, score, label in zip(boxes, scores, labels):
            if not isinstance(label, str):
                raise ValueError("invalid detector label")
            # Empty/partial text matches are not silently renamed as oscilloscopes.
            # A single-class prompt cannot yield another class; only empty text is dropped.
            if not label.strip():
                continue
            if not isinstance(box, list) or len(box) != 4:
                raise ValueError("invalid detector box")
            finite = [_number(v, "coordinate", -float("inf"), float("inf")) for v in box]
            # Grounding DINO can propose boxes extending beyond the image border.
            clipped = [max(0.0, min(v, bound)) for v, bound in zip(finite, (photo.width, photo.height, photo.width, photo.height))]
            candidates.append({"bbox_px": clipped, "confidence": score, "label": label.strip()})
        return candidates

    def detect_prompt(self, photo: Photo, prompt: str) -> list[dict[str, Any]]:
        """Score one explicit prompt, e.g. a combined multi-class prompt."""
        from PIL import Image

        with Image.open(BytesIO(photo.data)) as source:
            image = source.convert("RGB")
        try:
            return self._detect_prompt(image, prompt, photo)
        finally:
            image.close()

    def detect_on_image(self, image: Any, prompt: str) -> list[dict[str, Any]]:
        """Score one prompt on an in-memory image; no re-decoding for already-cropped frames."""
        return self._detect_prompt(image, prompt, Photo("memory", b"", "", image.width, image.height))


def run_photos(photos: list[Photo], detector: Any, *, target: str = TARGET) -> dict[str, Any]:
    rows, durations = [], []
    for photo in photos:
        started = time.perf_counter()
        try:
            candidates = detector.detect(photo)
        except Exception:
            detection = {**detection_from_candidates([], photo.width, photo.height, target=target), "error": "inference_failed"}
        else:
            try:
                detection = detection_from_candidates(candidates, photo.width, photo.height, target=target)
            except (ValueError, TypeError, OverflowError):
                detection = {**detection_from_candidates([], photo.width, photo.height, target=target), "error": "invalid_prediction"}
        elapsed = time.perf_counter() - started
        durations.append(elapsed)
        rows.append({
            "case_id": photo.case_id, "image_sha256": photo.sha256,
            "width": photo.width, "height": photo.height,
            "inference_seconds": elapsed, "detection": detection,
        })
    return {
        "schema_version": 1, "target": target, "backend": "grounding_dino_local",
        "prompt": PROMPT, "paid_api_calls": 0,
        "complete": all(not row["detection"].get("error") for row in rows),
        "results": rows,
        # First inference includes kernel warm-up; do not hide it in an average.
        "first_photo_seconds": durations[0] if durations else None,
        "subsequent_median_seconds": statistics.median(durations[1:]) if len(durations) > 1 else None,
        "timing_scope": "decode/preprocess/inference/postprocess/validation; errors included; excludes model loading and file reading",
    }


def save_previews(photos: list[Photo], results: list[dict[str, Any]], directory: Path) -> None:
    """Write separate labelled copies; never alter the original evaluation images."""
    from PIL import Image, ImageDraw

    directory.mkdir(parents=True, exist_ok=False)
    for photo, result in zip(photos, results, strict=True):
        with Image.open(BytesIO(photo.data)) as source:
            image = source.convert("RGB")
        try:
            draw = ImageDraw.Draw(image)
            detection = result["detection"]
            for index, candidate in enumerate(detection["candidates"], 1):
                box = candidate["bbox_px"]
                # Avoid native font rendering: it crashes in the current Windows
                # Pillow runtime. Scores/errors remain in the companion JSON.
                draw.rectangle(box, outline="red" if index == 1 else "orange", width=2)
            image.save(directory / f"{photo.case_id}.png")
        finally:
            image.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="示波器离线照片识别；默认只检查输入，不下载模型、不调用 API、不控制机器人")
    parser.add_argument("photos", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threshold", type=float, default=0.3, help="候选阈值；不是准确率，需用验证集选择")
    parser.add_argument("--run", action="store_true", help="显式运行本地模型；否则只做照片预检")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="instrument class config; defaults to config/instruments.json")
    parser.add_argument("--target", default=TARGET, help="instrument class key declared in the config")
    parser.add_argument("--preview-dir", type=Path, help="可选的新目录，保存标框照片副本；仅与 --run 一起使用")
    args = parser.parse_args(argv)
    try:
        _number(args.threshold, "threshold", 0, 1)
        config_path = args.config if args.config is not None else CONFIG_PATH
        classes = load_targets(config_path) if config_path.exists() else {TARGET: [PROMPT]}
        if args.target not in classes:
            raise ValueError("unknown target; list the keys in --config")
        prompts = classes[args.target]
        if args.output.exists():
            raise ValueError("输出已存在，请使用新文件名")
        if args.preview_dir and (not args.run or args.preview_dir.exists()):
            raise ValueError("--preview-dir 必须与 --run 一起使用，且目录不能已存在")
        if args.run and (args.model_dir is None or not args.model_dir.is_dir()):
            raise ValueError("--run 需要已存在的 --model-dir，程序不会自动下载")
        photos = load_photos(args.photos)
        if args.run:
            started = time.perf_counter()
            try:
                detector = GroundingDinoDetector(args.model_dir, device=args.device, threshold=args.threshold,
                                              target=args.target, prompts=prompts)
            except Exception:
                # Do not persist provider/library exception text or arbitrary paths/secrets.
                parser.exit(2, "模型加载失败：检查可选依赖、完整本地 safetensors 权重及设备；未回退到付费 API。\n")
            loading = time.perf_counter() - started
            result = run_photos(photos, detector, target=args.target)
            result.update(model_load_seconds=loading, device=args.device, threshold=args.threshold,
                          prompts=prompts,
                          model_dir=str(args.model_dir.resolve()))
        else:
            result = {"schema_version": 1, "status": "input_checked_only", "paid_api_calls": 0,
                      "photos": [{"case_id": p.case_id, "image_sha256": p.sha256,
                                  "width": p.width, "height": p.height} for p in photos]}
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        if args.preview_dir:
            save_previews(photos, result["results"], args.preview_dir)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"输入或输出无效：{exc}\n")
    print("已保存照片预检结果" if not args.run else "已保存识别结果（不等于实机验证通过）")
    return 1 if args.run and not result["complete"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
