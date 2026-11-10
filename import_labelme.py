#!/usr/bin/env python3
"""Convert LabelMe rectangle annotations to the existing offline evaluation schema."""
from __future__ import annotations

import argparse
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
from typing import Any

from evaluate_detections import _box, _number, _text, evaluate


def _image_bytes(annotation: dict[str, Any], path: Path) -> tuple[bytes, str]:
    image_path = annotation.get("imagePath")
    external = None
    if image_path:
        external = path.parent / _text(image_path, "imagePath")
    embedded = annotation.get("imageData")
    if embedded is not None:
        if not isinstance(embedded, str) or not embedded:
            raise ValueError("imageData 必须是非空 base64 字符串或 null")
        try:
            data = base64.b64decode(embedded, validate=True)
        except ValueError as exc:
            raise ValueError("imageData 不是有效的 base64 图片") from exc
        if external is not None and external.exists() and external.read_bytes() != data:
            raise ValueError("内嵌图片与 imagePath 指向的文件不同；请确认标注对应哪一张照片")
        return data, "embedded"
    if external is None:
        raise ValueError("没有 imageData，也没有 imagePath")
    return external.read_bytes(), "file"


def _image_size(data: bytes) -> tuple[int, int]:
    # Pillow handles image decoding; keep it optional for existing robot entry points.
    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError("缺少 Pillow，请安装 requirements-photo-evaluation.txt 中的依赖") from exc
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in ("JPEG", "PNG") or getattr(image, "n_frames", 1) != 1:
                raise ValueError("只支持单帧 JPEG/PNG 照片")
            # Some phone exports use the nonstandard value 0 (unspecified).
            # Use stored pixel coordinates for 0, as for a missing orientation.
            # Never rotate pixels implicitly: labels and inference share this rule.
            if image.getexif().get(274, 1) not in (0, 1):
                raise ValueError("图片带旋转/翻转 EXIF；请先固定图片方向，再重新标注")
            image.load()
            return image.size
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("无法解码图片，请检查图片文件") from exc


def _target_boxes(annotation: dict[str, Any], target: str, width: int, height: int) -> list[list[float]]:
    shapes = annotation.get("shapes")
    if not isinstance(shapes, list) or any(not isinstance(shape, dict) for shape in shapes):
        raise ValueError("shapes 必须是对象列表")
    boxes = []
    for shape in shapes:
        label = _text(shape.get("label"), "label")
        if label.casefold() != target.casefold():
            continue
        if shape.get("shape_type") != "rectangle":
            raise ValueError("示波器标注请使用 rectangle 矩形；本入口不转换多边形或其他形状")
        points = shape.get("points")
        if not isinstance(points, list) or len(points) != 2 or any(not isinstance(p, list) or len(p) != 2 for p in points):
            raise ValueError("rectangle 必须有两个 [x, y] 角点")
        xs = [_number(p[0], "横坐标", 0, width) for p in points]
        ys = [_number(p[1], "纵坐标", 0, height) for p in points]
        boxes.append(_box([min(xs), min(ys), max(xs), max(ys)], width, height))
    flags = annotation.get("flags", {})
    if not isinstance(flags, dict) or type(flags.get("target_absent", False)) is not bool:
        raise ValueError("flags.target_absent 必须是布尔值")
    absent = flags.get("target_absent", False)
    if boxes and absent:
        raise ValueError("有目标框却同时标记 target_absent=true，请修正标注")
    if not boxes and not absent:
        raise ValueError("没有目标框；确认照片无目标后，请设置图片级 flags.target_absent=true")
    return boxes


def convert_files(paths: list[Path], *, target: str = "示波器", sample_kind: str) -> dict[str, Any]:
    target = _text(target, "target")
    if sample_kind not in ("lab_photos", "synthetic_fixture"):
        raise ValueError("sample_kind 必须明确指定 lab_photos 或 synthetic_fixture")
    cases, seen_ids, seen_images = [], set(), set()
    for path in paths:
        path = Path(path)
        try:
            annotation = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(annotation, dict):
                raise ValueError("标注文件必须为 JSON 对象")
            data, source = _image_bytes(annotation, path)
            width, height = _image_size(data)
            for field, actual in (("imageWidth", width), ("imageHeight", height)):
                if type(annotation.get(field)) is not int or annotation[field] != actual:
                    raise ValueError(f"{field} 与实际图片尺寸不一致")
            case_id = _text(path.stem, "样本 id")
            digest = hashlib.sha256(data).hexdigest()
            if case_id in seen_ids:
                raise ValueError(f"重复样本 id: {case_id}")
            if digest in seen_images:
                raise ValueError("重复照片：相同图片字节不能作为多个独立样本")
            boxes = _target_boxes(annotation, target, width, height)
            cases.append({"id": case_id, "image_sha256": digest, "width": width, "height": height,
                          "target_boxes_px": boxes, "annotation_file": str(path.resolve()), "image_source": source})
            seen_ids.add(case_id)
            seen_images.add(digest)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    result = {"schema_version": 1, "target": target, "sample_kind": sample_kind, "cases": cases}
    # Reuse the scorer's schema validation instead of defining a second label format.
    evaluate(result, {"schema_version": 1, "results": []})
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导入 LabelMe 矩形标注和实际照片，生成离线核对工具的人工答案")
    parser.add_argument("annotations", type=Path, help="包含 LabelMe JSON 文件的目录（不递归）")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", default="示波器")
    parser.add_argument("--sample-kind", choices=("lab_photos", "synthetic_fixture"), required=True)
    args = parser.parse_args(argv)
    try:
        if not args.annotations.is_dir():
            raise ValueError("annotations 必须是标注目录")
        if args.output.exists():
            raise ValueError("输出文件已存在，请选择新文件名")
        result = convert_files(sorted(args.annotations.glob("*.json")), target=args.target, sample_kind=args.sample_kind)
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"导入失败：{exc}\n")
    print(f"已导入 {len(result['cases'])} 张照片的人工标注：{args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
