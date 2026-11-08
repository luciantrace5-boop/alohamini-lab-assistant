#!/usr/bin/env python3
"""Training-free instrument classification: SigLIP embeddings + kNN prototypes.

Photos are grouped by folder name; a trailing number is treated as a different
physical unit of the same class (e.g. oscilloscope 1/2/3). Leave-one-out keeps
the query photo out of the reference set, and --holdout-instance additionally
removes every photo of the same unit so the score measures cross-unit transfer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any

NEGATIVE_CLASS = "not_an_instrument"
CACHE_VERSION = 1


def class_of(folder: str) -> str:
    """Folder name is either a class (with trailing unit number) or class__unit."""
    return re.sub(r"[0-9]+$", "", folder.split("__")[0]).strip()


def collect(root: Path) -> tuple[list[dict], list[str]]:
    files, problems = [], []
    seen = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                problems.append("duplicate image skipped: %s == %s" % (path, seen[digest]))
                continue
            seen[digest] = path
            files.append({"path": path, "class": class_of(folder.name), "unit": folder.name})
    return files, problems


def embed_images(model, processor, torch, images, device: str):
    tensors = []
    for image in images:
        inputs = processor(images=[image], return_tensors="pt").to(device)
        with torch.inference_mode():
            features = model.get_image_features(**inputs)
        if not isinstance(features, torch.Tensor):
            # transformers 5.x wraps image features in an output object.
            for name in ("image_embeds", "pooler_output"):
                value = getattr(features, name, None)
                if isinstance(value, torch.Tensor):
                    features = value
                    break
            else:
                raise ValueError("model returned no image features")
        tensors.append(features)
    out = torch.cat(tensors).float()
    return out / out.norm(dim=-1, keepdim=True)


def embed(model, processor, torch, paths: list[Path], device: str):
    from PIL import Image

    images = []
    for path in paths:
        with Image.open(path) as handle:
            images.append(handle.convert("RGB"))
    return embed_images(model, processor, torch, images, device)


def reference_fingerprint(items: list[dict], model_dir: Path, prototype_mode: str, pad: float) -> tuple[dict, str]:
    """参考图清单 + 模型 + 取景方式共同决定缓存是否仍然有效。"""
    manifest: dict[str, Any] = {
        "version": CACHE_VERSION,
        "model": str(Path(model_dir).resolve()),
        "prototype_mode": prototype_mode,
        "pad": round(float(pad), 4),
        "samples": [],
    }
    for item in items:
        manifest["samples"].append({
            "path": str(item["path"].resolve()),
            "class": item["class"],
            "sha256": hashlib.sha256(item["path"].read_bytes()).hexdigest(),
        })
    digest = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return manifest, digest


def cache_file(cache_dir: Path, digest: str) -> Path:
    return Path(cache_dir) / ("prototypes-%s.npz" % digest[:12])


def load_prototype_cache(cache_dir: Path, digest: str) -> tuple[Any, list[str]] | None:
    """命中时返回 (归一化特征, 类别名列表)；指纹不符或文件损坏时返回 None。"""
    path = cache_file(cache_dir, digest)
    if not path.is_file():
        return None
    import numpy as np

    try:
        with np.load(path, allow_pickle=False) as data:
            if str(data["digest"]) != digest:
                return None
            return data["embeddings"].astype(np.float32), [str(name) for name in data["names"]]
    except (OSError, ValueError, KeyError):
        # 缓存只是加速手段，任何时候坏了都应该回退到重新计算。
        return None


def save_prototype_cache(cache_dir: Path, digest: str, embeddings: Any, names: list[str]) -> Path:
    import numpy as np

    path = cache_file(cache_dir, digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = embeddings.detach().cpu().numpy() if hasattr(embeddings, "detach") else np.asarray(embeddings)
    np.savez(path, digest=np.array(digest), embeddings=np.asarray(array, dtype=np.float32), names=np.array(names))
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Leave-one-out kNN over SigLIP image embeddings")
    parser.add_argument("photos", type=Path, help="root with one sub-folder per device")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--negatives", type=Path, help="folder of target-absent photos")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--holdout-instance", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.exit(2, "output already exists\n")
    if not args.model_dir.is_dir():
        parser.exit(2, "model dir not found\n")
    if args.k < 1:
        parser.exit(2, "k must be >= 1\n")

    items, problems = collect(args.photos)
    if args.negatives:
        for path in sorted(p for p in args.negatives.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
            items.append({"path": path, "class": NEGATIVE_CLASS, "unit": NEGATIVE_CLASS})
    if not items:
        parser.exit(2, "no photos found\n")

    import torch
    from transformers import AutoImageProcessor, AutoModel

    # Image-only pipeline: loading the tokenizer would add a SentencePiece
    # dependency that nothing here needs.
    processor = AutoImageProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(args.model_dir), local_files_only=True).to(args.device).eval()
    embeddings = embed(model, processor, torch, [item["path"] for item in items], args.device)

    positives = [i for i, item in enumerate(items) if item["class"] != NEGATIVE_CLASS]
    negatives = [i for i, item in enumerate(items) if item["class"] == NEGATIVE_CLASS]
    rows = []
    for index in positives:
        allowed = [j for j in range(len(items)) if j != index and items[j]["class"] != NEGATIVE_CLASS]
        if args.holdout_instance:
            allowed = [j for j in allowed if items[j]["unit"] != items[index]["unit"]]
        if negatives:
            allowed.extend(j for j in negatives if j != index)
        if not allowed:
            continue
        similarity = embeddings[allowed] @ embeddings[index]
        take = min(args.k, len(allowed))
        top = similarity.topk(take)
        votes = {}
        for score, position in zip(top.values.tolist(), top.indices.tolist()):
            name = items[allowed[position]]["class"]
            votes[name] = votes.get(name, 0.0) + score
        predicted = max(votes, key=votes.get)
        rows.append({
            "file": str(items[index]["path"].name),
            "unit": items[index]["unit"],
            "truth": items[index]["class"],
            "predicted": predicted,
            "correct": predicted == items[index]["class"],
            "best_similarity": round(top.values[0].item(), 4),
        })

    negative_rows = []
    for index in negatives:
        allowed = [j for j in range(len(items)) if j != index]
        similarity = embeddings[allowed] @ embeddings[index]
        take = min(args.k, len(allowed))
        top = similarity.topk(take)
        votes = {}
        for score, position in zip(top.values.tolist(), top.indices.tolist()):
            name = items[allowed[position]]["class"]
            votes[name] = votes.get(name, 0.0) + score
        negative_rows.append({"file": str(items[index]["path"].name),
                              "predicted": max(votes, key=votes.get),
                              "best_similarity": round(top.values[0].item(), 4)})
    rejected = sum(1 for row in negative_rows if row["predicted"] == NEGATIVE_CLASS)

    total = len(rows)
    correct = sum(1 for row in rows if row["correct"])
    per_class, per_unit = {}, {}
    for row in rows:
        per_class.setdefault(row["truth"], [0, 0])
        per_class[row["truth"]][0] += 1
        per_class[row["truth"]][1] += int(row["correct"])
        per_unit.setdefault(row["unit"], [0, 0])
        per_unit[row["unit"]][0] += 1
        per_unit[row["unit"]][1] += int(row["correct"])
    confusion = {}
    for row in rows:
        confusion.setdefault(row["truth"], {})
        confusion[row["truth"]][row["predicted"]] = confusion[row["truth"]].get(row["predicted"], 0) + 1

    payload = {
        "scope": "training-free SigLIP kNN, leave-one-out; no annotation, no detector",
        "model_dir": str(args.model_dir),
        "device": args.device,
        "k": args.k,
        "holdout_instance": args.holdout_instance,
        "photos": total,
        "negatives": len(negatives),
        "top1_correct": correct,
        "top1_accuracy": round(correct / total, 4) if total else 0.0,
        "per_class": {k: {"photos": v[0], "correct": v[1]} for k, v in per_class.items()},
        "per_unit": {k: {"photos": v[0], "correct": v[1]} for k, v in per_unit.items()},
        "confusion": confusion,
        "negatives_evaluated": len(negative_rows),
        "negatives_rejected": rejected,
        "negative_rows": negative_rows,
        "skipped": problems,
        "results": rows,
    }
    (args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print("photos %d  top1 %.1f%% (%d/%d)  k=%d  holdout_instance=%s" %
          (total, 100.0 * correct / total, correct, total, args.k, args.holdout_instance))
    for name, value in sorted(per_class.items(), key=lambda kv: -kv[1][0]):
        print("  %-24s %2d/%2d" % (name, value[1], value[0]))
    if negative_rows:
        print("negatives rejected %d/%d" % (rejected, len(negative_rows)))
    print("saved", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
