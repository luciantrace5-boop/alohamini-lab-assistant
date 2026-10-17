#!/usr/bin/env python3
"""Score saved detect.results entries offline; never import the robot or call APIs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from typing import Any


OUTCOMES = (
    "correct_localization", "wrong_location", "miss", "false_alarm",
    "correct_absence", "error", "missing",
)


def _number(value: Any, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是数值")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or not low <= value <= high:
        raise ValueError(f"{name} 必须在 {low}..{high} 内且有限")
    return float(value)


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必须是非空字符串")
    return value.strip()


def _sha256(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("image_sha256 必须是 64 位小写十六进制摘要")
    return value


def _box(value: Any, width: int, height: int) -> list[float]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError("bbox_px 必须为 [left, top, right, bottom]")
    box = [_number(v, "坐标", 0, limit) for v, limit in zip(value, (width, height, width, height))]
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError("目标框必须有正面积且坐标顺序正确")
    return box


def intersection_over_union(a: list[float], b: list[float]) -> float:
    """Intersection area divided by union area; both boxes must be validated."""
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap)


def _records(document: Any, key: str) -> list[dict[str, Any]]:
    if not isinstance(document, dict) or type(document.get("schema_version")) is not int or document["schema_version"] != 1:
        raise ValueError("schema_version 必须为整数 1")
    records = document.get(key)
    if not isinstance(records, list) or any(not isinstance(item, dict) for item in records):
        raise ValueError(f"{key} 必须是对象列表")
    return records


def _score(case: dict[str, Any], saved: dict[str, Any], target: str,
           confidence_min: float, iou_min: float) -> dict[str, Any]:
    # Prediction failures remain visible; they are never treated as negative images.
    try:
        if _sha256(saved.get("image_sha256")) != case["image_sha256"]:
            raise ValueError("照片摘要不一致，不能把其他照片的结果用于本样本")
        detection = saved.get("detection")
        if not isinstance(detection, dict):
            raise ValueError("detection 必须是 detect.results 中的一个对象")
        if _text(detection.get("query"), "query").casefold() != target.casefold():
            raise ValueError("query 与本次评估目标不一致")
        if detection.get("error"):
            # Do not copy arbitrary API error text (which may contain credentials).
            raise ValueError("识别入口记录了 error；请在原始日志中检查")
        if type(detection.get("found")) is not bool:
            raise ValueError("found 必须是布尔值")
        confidence = _number(detection.get("confidence"), "confidence", 0, 1)
        box = None
        if detection["found"]:
            box = _box(detection.get("bbox_px"), case["width"], case["height"])
        elif detection.get("bbox_px") is not None:
            raise ValueError("found=false 时 bbox_px 必须为 null 或省略")
    except ValueError as exc:
        return {"outcome": "error", "reason": str(exc)}

    expected = case["target_boxes_px"]
    accepted = detection["found"] and confidence >= confidence_min
    best_iou = max((intersection_over_union(box, truth) for truth in expected), default=0.0) if box else None
    if not accepted:
        outcome = "miss" if expected else "correct_absence"
    elif not expected:
        outcome = "false_alarm"
    else:
        outcome = "correct_localization" if best_iou >= iou_min else "wrong_location"
    return {"outcome": outcome, "accepted": accepted, "confidence": confidence, "best_iou": best_iou}


def evaluate(labels: Any, predictions: Any, *, confidence_min: float = 0.7,
             iou_min: float = 0.5) -> dict[str, Any]:
    """Evaluate one candidate per photo against any labelled instance of the target."""
    confidence_min = _number(confidence_min, "confidence_min", 0, 1)
    iou_min = _number(iou_min, "iou_min", 0, 1)
    if iou_min == 0:
        raise ValueError("iou_min 必须大于 0")
    cases = _records(labels, "cases")
    records = _records(predictions, "results")
    if not cases:
        raise ValueError("cases 不能为空；没有样本不能生成评估结果")
    target = _text(labels.get("target"), "target")
    if labels.get("sample_kind") not in ("lab_photos", "synthetic_fixture"):
        raise ValueError("sample_kind 必须是 lab_photos 或 synthetic_fixture")

    indexed_cases = {}
    for case in cases:
        case_id = _text(case.get("id"), "id")
        if case_id in indexed_cases:
            raise ValueError(f"重复样本 id: {case_id}")
        for dimension in ("width", "height"):
            if type(case.get(dimension)) is not int or case[dimension] <= 0:
                raise ValueError(f"{case_id}: {dimension} 必须是正整数")
        _sha256(case.get("image_sha256"))
        boxes = case.get("target_boxes_px")
        if not isinstance(boxes, list):
            raise ValueError(f"{case_id}: target_boxes_px 必须是列表；空列表表示确认没有目标")
        for box in boxes:
            _box(box, case["width"], case["height"])
        indexed_cases[case_id] = case

    indexed_predictions = {}
    for record in records:
        case_id = _text(record.get("case_id"), "case_id")
        if case_id not in indexed_cases:
            raise ValueError(f"结果包含未标注的样本: {case_id}")
        if case_id in indexed_predictions:
            raise ValueError(f"同一样本有重复结果: {case_id}")
        indexed_predictions[case_id] = record

    rows = []
    for case_id, case in indexed_cases.items():
        saved = indexed_predictions.get(case_id)
        result = ({"outcome": "missing", "reason": "没有保存的识别结果"} if saved is None else
                  _score(case, saved, target, confidence_min, iou_min))
        rows.append({"case_id": case_id, "target_present": bool(case["target_boxes_px"]), **result})
    counts = Counter(row["outcome"] for row in rows)
    scored = len(rows) - counts["missing"] - counts["error"]
    return {
        "schema_version": 1, "target": target, "sample_kind": labels["sample_kind"],
        "scope": "one_candidate_per_photo_any_labelled_target",
        "confidence_min": confidence_min, "iou_min": iou_min,
        "total_cases": len(rows), "scored_cases": scored, "complete": scored == len(rows),
        "counts": {name: counts[name] for name in OUTCOMES}, "results": rows,
        "limitations": [
            "仅核对保存的识别结果与人工标注；不调用模型、不读取照片、不验证导航或到达。",
            "照片摘要用于核对两份记录；生成摘要、照片尺寸和人工标注的真实性需由采集环节保证。",
            "每张照片只评估一个候选框，命中任一已标注目标即算定位正确；不是多目标检测评估。",
            "synthetic_fixture 是人为构造的程序样例，不能用于声明真实识别能力。",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="离线核对照片标注与保存的 detect 结果，不连接相机、API 或机器人")
    parser.add_argument("labels", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--confidence-min", type=float, default=0.7)
    parser.add_argument("--iou-min", type=float, default=0.5)
    args = parser.parse_args(argv)
    try:
        labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
        predictions = json.loads(args.predictions.read_text(encoding="utf-8-sig"))
        report = evaluate(labels, predictions, confidence_min=args.confidence_min, iou_min=args.iou_min)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"输入无效：{exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
