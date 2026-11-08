#!/usr/bin/env python3
"""实时仪器识别：从摄像头抓帧，跑"检测 → 裁剪 → 分类"两阶段链路。

模型和参考图特征只在启动时加载一次，参考图向量缓存到 .cache/，第二次启动
跳过重算。树莓派 CPU 上单帧推理较慢，可用 --interval 限制识别频率，让采集和
推理解耦；--frames 用于限制总帧数，方便一次实测。

摄像头设备号会随插拔变化，务必用 by-id 符号链接而不是 /dev/videoN。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from PIL import Image

from detect_and_classify import DEFAULT_CACHE_DIR, InstrumentClassifier


def draw_detections(frame, detections: list[dict]) -> None:
    import cv2

    for detection in detections:
        left, top, right, bottom = detection["bbox_px"]
        color = (0, 200, 0) if detection["is_instrument"] else (0, 0, 220)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        text = "%s %.2f" % (detection["predicted"], detection["similarity"])
        cv2.putText(frame, text, (left + 4, max(14, top - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def summary(detections: list[dict]) -> str:
    kept = [d for d in detections if d["is_instrument"]]
    if not kept:
        return "no instrument"
    return ", ".join("%s %.2f" % (d["predicted"], d["similarity"]) for d in kept)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="摄像头实时仪器识别")
    parser.add_argument("--camera", required=True,
                        help="摄像头设备，优先用 by-id 符号链接，如 /dev/v4l/by-id/usb-...-video-index0")
    parser.add_argument("--instruments", type=Path, required=True, help="参考图根目录，一个子文件夹一台设备")
    parser.add_argument("--negatives", type=Path, help="无目标负样本目录")
    parser.add_argument("--model-dir", type=Path, required=True, help="SigLIP 模型目录")
    parser.add_argument("--detector-model-dir", type=Path, required=True, help="Grounding DINO 模型目录")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threshold", type=float, default=0.15)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--min-area", type=float, default=0.02)
    parser.add_argument("--max-area", type=float, default=0.9)
    parser.add_argument("--pad", type=float, default=0.08)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--interval", type=float, default=0.0, help="两次识别之间的最小间隔秒数")
    parser.add_argument("--frames", type=int, default=0, help="最多处理多少帧，0 表示持续运行")
    parser.add_argument("--output", type=Path, help="逐帧结果追加写入 JSONL")
    parser.add_argument("--save-dir", type=Path, help="保存带标注的帧，用于事后核对")
    parser.add_argument("--window", action="store_true", help="显示预览窗口；无显示器时不要开")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--no-cache", action="store_true", help="禁用参考图特征缓存")
    args = parser.parse_args(argv)

    import cv2

    # 先开摄像头：相机不可用时应立刻失败，而不是等模型加载完再报错。
    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        parser.exit(2, "无法打开摄像头：%s\n" % args.camera)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    classifier = InstrumentClassifier(
        instruments=args.instruments, negatives=args.negatives, model_dir=args.model_dir,
        detector_model_dir=args.detector_model_dir, device=args.device, threshold=args.threshold,
        k=args.k, nms_iou=args.nms_iou, min_area=args.min_area, max_area=args.max_area,
        pad=args.pad, cache_dir=None if args.no_cache else args.cache_dir,
    )
    print("prototypes %d  classes %d  cache %s" % (
        len(classifier.items), classifier.class_count, "hit" if classifier.cache_hit else "built"))

    if args.save_dir:
        args.save_dir.mkdir(parents=True, exist_ok=True)
    stream = None
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        stream = args.output.open("a", encoding="utf-8")

    processed = 0
    read_failures = 0
    try:
        while True:
            if args.frames and processed >= args.frames:
                break
            loop_started = time.perf_counter()
            ok, frame = capture.read()
            if not ok:
                read_failures += 1
                # 偶发掉帧很常见，连续失败才认为设备真的断了。
                if read_failures >= 10:
                    print("连续 10 次读帧失败，退出")
                    break
                time.sleep(0.1)
                continue
            read_failures = 0
            processed += 1

            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            started = time.perf_counter()
            detections = classifier.predict(image)
            elapsed = time.perf_counter() - started

            row = {
                "frame": processed,
                "timestamp": round(time.time(), 3),
                "width": image.width,
                "height": image.height,
                "inference_seconds": round(elapsed, 3),
                "detections": detections,
            }
            if stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
            print("帧 %4d  %.1fs  %s" % (processed, elapsed, summary(detections)))

            if args.save_dir:
                draw_detections(frame, detections)
                cv2.imwrite(str(args.save_dir / ("frame-%04d.jpg" % processed)), frame)
            if args.window:
                draw_detections(frame, detections)
                cv2.imshow("instruments", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            wait = args.interval - (time.perf_counter() - loop_started)
            if wait > 0:
                time.sleep(wait)
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        capture.release()
        if args.window:
            cv2.destroyAllWindows()
        if stream:
            stream.close()
    print("processed %d frames" % processed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
