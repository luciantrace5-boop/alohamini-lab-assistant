#!/usr/bin/env python3
"""Two-stage pipeline: Grounding DINO proposes boxes, SigLIP kNN names each crop.

Offline only. No camera, no robot action, no automatic downloads.
"""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageDraw

from detect_instruments import CONFIG_PATH, GroundingDinoDetector, load_photos, load_targets
from knn_instruments import NEGATIVE_CLASS, collect, embed_images


def iou(box: list[float], other: list[float]) -> float:
    left = max(box[0], other[0])
    top = max(box[1], other[1])
    right = min(box[2], other[2])
    bottom = min(box[3], other[3])
    if right <= left or bottom <= top:
        return 0.0
    overlap = (right - left) * (bottom - top)
    area_a = (box[2] - box[0]) * (box[3] - box[1])
    area_b = (other[2] - other[0]) * (other[3] - other[1])
    return overlap / (area_a + area_b - overlap)


def nms(candidates: list[dict], threshold: float) -> list[dict]:
    ordered = sorted(candidates, key=lambda item: item["confidence"], reverse=True)
    kept = []
    for candidate in ordered:
        if all(iou(candidate["bbox_px"], other["bbox_px"]) < threshold for other in kept):
            kept.append(candidate)
    return kept


def filter_by_area(candidates: list[dict], width: int, height: int, min_fraction: float, max_fraction: float) -> list[dict]:
    frame = float(width * height)
    kept = []
    for candidate in candidates:
        box = candidate["bbox_px"]
        fraction = (box[2] - box[0]) * (box[3] - box[1]) / frame
        if min_fraction <= fraction <= max_fraction:
            kept.append(candidate)
    return kept


def crop_with_padding(image: Image.Image, box: list[float], pad: float) -> Image.Image:
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    left = max(0.0, left - width * pad)
    top = max(0.0, top - height * pad)
    right = min(float(image.width), right + width * pad)
    bottom = min(float(image.height), bottom + height * pad)
    return image.crop((int(left), int(top), max(int(right), int(left) + 1), max(int(bottom), int(top) + 1)))


def vote(similarity, item_classes: list[str], k: int) -> tuple[str, float]:
    """Average the top-k cosine similarities per instrument class."""
    allowed = [i for i in range(len(item_classes)) if item_classes[i] != NEGATIVE_CLASS]
    if not allowed:
        return "unknown", 0.0
    order = sorted(allowed, key=lambda i: similarity[i], reverse=True)[:k]
    scores: dict[str, list[float]] = {}
    for index in order:
        scores.setdefault(item_classes[index], []).append(float(similarity[index]))
    best = max(scores.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))
    return best[0], round(sum(best[1]) / len(best[1]), 4)


def crop_reference(image: Image.Image, candidates: list[dict], pad: float) -> Image.Image:
    """Best box of a reference photo, so prototypes and queries share the same framing."""
    if not candidates:
        return image
    best = max(candidates, key=lambda item: item["confidence"])
    return crop_with_padding(image, best["bbox_px"], pad)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detect boxes then classify each crop with SigLIP kNN")
    parser.add_argument("photos", type=Path)
    parser.add_argument("--instruments", type=Path, required=True, help="reference photo root, one folder per device")
    parser.add_argument("--negatives", type=Path, help="folder of target-absent photos")
    parser.add_argument("--model-dir", type=Path, required=True, help="SigLIP model directory")
    parser.add_argument("--detector-model-dir", type=Path, required=True, help="Grounding DINO model directory")
    parser.add_argument("--threshold", type=float, default=0.15)
    parser.add_argument("--prototype-mode", choices=("crop", "whole"), default="whole",
                        help="crop framing raised every similarity and removed the negative margin")
    parser.add_argument("--pad", type=float, default=0.08)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--nms-iou", type=float, default=0.5, help="0 keeps every box")
    parser.add_argument("--min-area", type=float, default=0.02, help="fraction of the frame")
    parser.add_argument("--max-area", type=float, default=0.9, help="fraction of the frame")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path)
    parser.add_argument("--prototype-dir", type=Path, help="optional dump of the prototype crops")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.exit(2, "output already exists\n")
    if args.preview_dir and args.preview_dir.exists():
        parser.exit(2, "preview dir already exists\n")
    if args.prototype_dir and args.prototype_dir.exists():
        parser.exit(2, "prototype dir already exists\n")

    classes = load_targets(CONFIG_PATH)
    combined = " ".join(p for prompts in classes.values() for p in prompts)

    items, problems = collect(args.instruments)
    if args.negatives:
        for path in sorted(p for p in args.negatives.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
            items.append({"path": path, "class": NEGATIVE_CLASS, "unit": NEGATIVE_CLASS})
    if not items:
        parser.exit(2, "no reference photos found\n")

    import torch
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(args.model_dir), local_files_only=True).to(args.device).eval()
    detector = GroundingDinoDetector(args.detector_model_dir, device=args.device, threshold=args.threshold)

    prototype_images, prototype_names = [], []
    if args.prototype_dir:
        args.prototype_dir.mkdir(parents=True, exist_ok=False)
    for item in items:
        with Image.open(item["path"]) as source:
            image = source.convert("RGB")
        if args.prototype_mode == "crop":
            candidates = detector.detect_on_image(image, combined)
            crops = nms(filter_by_area(candidates, image.width, image.height, args.min_area, args.max_area), args.nms_iou)
        else:
            crops = []
        # copy(): without a detection the whole image is returned, so detach it before closing.
        prototype = crop_reference(image, crops, args.pad).copy()
        image.close()
        prototype_images.append(prototype)
        prototype_names.append(item["class"])
        if args.prototype_dir:
            prototype.save(args.prototype_dir / ("%03d_%s.jpg" % (len(prototype_names), item["class"])))

    prototypes = embed_images(model, processor, torch, prototype_images, args.device)

    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=False)

    rows = []
    for photo in load_photos(args.photos):
        with Image.open(BytesIO(photo.data)) as source:
            image = source.convert("RGB")
        source.close()
        candidates = detector.detect_on_image(image, combined)
        candidates = nms(filter_by_area(candidates, photo.width, photo.height, args.min_area, args.max_area), args.nms_iou)
        crops = [crop_with_padding(image, candidate["bbox_px"], args.pad) for candidate in candidates]
        features = embed_images(model, processor, torch, crops, args.device) if crops else None
        detections = []
        for index, candidate in enumerate(candidates):
            similarity = features[index] @ prototypes.T
            predicted, score = vote(similarity.tolist(), prototype_names, args.k)
            negative_similarity = max(
                (float(similarity[j]) for j in range(len(items)) if prototype_names[j] == NEGATIVE_CLASS),
                default=None,
            )
            is_target = negative_similarity is None or score > negative_similarity
            detections.append({
                "n": index + 1,
                "detector_score": round(candidate["confidence"], 4),
                "bbox_px": [round(v) for v in candidate["bbox_px"]],
                "predicted": predicted,
                "similarity": score,
                "negative_similarity": round(negative_similarity, 4) if negative_similarity is not None else None,
                "is_instrument": is_target,
            })
        if args.preview_dir:
            draw = ImageDraw.Draw(image)
            for detection in detections:
                color = "lime" if detection["is_instrument"] else "red"
                draw.rectangle(detection["bbox_px"], outline=color, width=3)
                draw.text((detection["bbox_px"][0] + 4, detection["bbox_px"][1] + 4), str(detection["n"]), fill=color)
            image.save(args.preview_dir / (photo.case_id + ".png"))
        image.close()
        rows.append({"case_id": photo.case_id, "width": photo.width, "height": photo.height, "detections": detections})

    payload = {
        "schema_version": 1,
        "scope": "offline two-stage pipeline; no annotation, no accuracy claim",
        "detector": "grounding_dino_local @ threshold %.2f" % args.threshold,
        "classifier": "siglip kNN, k=%d, %d prototypes, %d classes"
                      % (args.k, len(items), len(set(prototype_names))),
        "postprocess": {"nms_iou": args.nms_iou, "min_area": args.min_area, "max_area": args.max_area},
        "prototype_mode": args.prototype_mode,
        "paid_api_calls": 0,
        "skipped": problems,
        "photos": rows,
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    for row in rows:
        kept = [d for d in row["detections"] if d["is_instrument"]]
        print("%-14s boxes %2d  kept %2d  %s" % (
            row["case_id"], len(row["detections"]), len(kept),
            ", ".join("%s %.2f" % (d["predicted"], d["similarity"]) for d in kept[:6])))
    print("saved", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
