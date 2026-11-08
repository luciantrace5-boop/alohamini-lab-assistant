#!/usr/bin/env python3
"""Zero-shot class probe: which instrument prompts fire on the same photos.

Two modes:
  single    one forward per (photo, class); scores are not comparable across classes
  combined  one forward per photo with every class prompt at once; the detector's
            text labels compete inside the same logits, which is the honest way
            to ask whether classes are separable

No ground truth, no accuracy claim, no robot action.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from detect_instruments import CONFIG_PATH, GroundingDinoDetector, load_photos, load_targets


def resolve_class(label: str, classes: dict[str, list[str]]) -> str:
    """Map a returned span back to a configured class, preferring exact matches."""
    text = label.strip().casefold().rstrip(".")
    if not text:
        return "unnamed"
    hits = []
    for name, prompts in classes.items():
        for prompt in prompts:
            candidate = prompt.casefold().rstrip(".")
            if text == candidate:
                return name
            if text in candidate:
                hits.append((len(candidate), name))
    return max(hits)[1] if hits else "unmatched"


def probe_single(detector, photo, classes):
    row = {}
    for name, prompts in classes.items():
        detector.target = name
        detector.prompts = prompts
        candidates = detector.detect(photo)
        best = candidates[0] if candidates else None
        row[name] = {"confidence": best["confidence"] if best else 0.0,
                     "bbox_px": best["bbox_px"] if best else None,
                     "candidates": len(candidates)}
    return row, 1


def probe_combined(detector, photo, classes, prompt):
    candidates = detector.detect_prompt(photo, prompt)
    row = {}
    for name in classes:
        row[name] = {"confidence": 0.0, "bbox_px": None, "candidates": 0}
    unmatched = 0
    for candidate in candidates:
        name = resolve_class(candidate["label"], classes)
        if name not in row:
            unmatched += 1
            continue
        entry = row[name]
        entry["candidates"] += 1
        if candidate["confidence"] > entry["confidence"]:
            entry["confidence"] = candidate["confidence"]
            entry["bbox_px"] = candidate["bbox_px"]
    return row, unmatched


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe instrument prompts on the same photos")
    parser.add_argument("photos", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threshold", type=float, default=0.15, help="low threshold to expose every proposal")
    parser.add_argument("--mode", choices=("single", "combined"), default="single")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.exit(2, "output already exists; choose a new file name\n")
    if not args.config.is_file():
        parser.exit(2, "instrument config not found: %s\n" % args.config)
    classes = load_targets(args.config)
    photos = load_photos(args.photos)

    started = time.perf_counter()
    detector = GroundingDinoDetector(args.model_dir, device=args.device, threshold=args.threshold)
    loading = time.perf_counter() - started

    prompt = " ".join(p for prompts in classes.values() for p in prompts)
    matrix, unmatched_total, forwards = {}, 0, 0
    for photo in photos:
        if args.mode == "combined":
            row, unmatched = probe_combined(detector, photo, classes, prompt)
            unmatched_total += unmatched
            forwards += 1
        else:
            row, calls = probe_single(detector, photo, classes)
            forwards += calls
        matrix[photo.case_id] = row

    result = {
        "schema_version": 1,
        "scope": "prompt probe only; no ground truth and no accuracy claim",
        "mode": args.mode,
        "paid_api_calls": 0,
        "model_load_seconds": loading,
        "device": args.device,
        "threshold": args.threshold,
        "prompts_forwarded": forwards,
        "unmatched_labels": unmatched_total,
        "combined_prompt": prompt if args.mode == "combined" else None,
        "classes": classes,
        "matrix": matrix,
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

    order = list(classes)
    print("mode=%s classes: %s" % (args.mode, ", ".join("%d=%s" % (i + 1, n) for i, n in enumerate(order))))
    print("case_id".ljust(18) + "".join(("%d" % (i + 1)).rjust(8) for i in range(len(order))))
    for case_id, row in matrix.items():
        print(case_id.ljust(18) + "".join(("%.2f" % row[n]["confidence"]).rjust(8) for n in order))
    if args.mode == "combined":
        print("unmatched labels:", unmatched_total)
    print("saved", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
