"""从同一批合成测试帧构造单因素与组合受控退化集。

条件包括 color、scale、blur、jpeg 与 all。所有条件共享同一批 sample_id，
scale 条件会同步变换 YOLO 标签与 meta 中的英雄、遮挡物、信号和防御塔坐标。

用法:
  python src/make_controlled_degradations.py \
      --source-root ../moba-minimap/data/synth \
      --out ../controlled_data --split test
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BLUE_TOWERS = [
    (85, 300), (85, 215), (115, 150),
    (150, 362), (215, 297), (285, 227),
    (212, 445), (265, 445), (330, 440),
    (90, 425), (85, 400),
]

CONDITIONS = ("color", "scale", "blur", "jpeg", "all")


def all_towers() -> list[dict[str, float | str]]:
    towers = []
    for x, y in BLUE_TOWERS:
        towers.append({"x": float(x), "y": float(y), "r": 7.0, "kind": "tower"})
        towers.append({"x": float(512 - x), "y": float(512 - y), "r": 7.0, "kind": "tower"})
    return towers


def transform_point(x: float, y: float, factor: float) -> tuple[float, float]:
    return (x - 256.0) * factor + 256.0, (y - 256.0) * factor + 256.0


def apply_color(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-8, 8)) % 180
    hsv[..., 1] *= rng.uniform(0.85, 1.10)
    hsv[..., 2] *= rng.uniform(0.80, 1.15)
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)


def apply_scale(arr: np.ndarray, factor: float) -> np.ndarray:
    height, width = arr.shape[:2]
    new_h, new_w = int(height * factor), int(width * factor)
    resized = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    if factor < 1.0:
        padded = np.zeros_like(arr)
        oy, ox = (height - new_h) // 2, (width - new_w) // 2
        padded[oy:oy + new_h, ox:ox + new_w] = resized
        return padded
    oy, ox = (new_h - height) // 2, (new_w - width) // 2
    return resized[oy:oy + height, ox:ox + width]


def apply_blur(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    sigma = rng.uniform(0.4, 1.0)
    return cv2.GaussianBlur(arr, (0, 0), sigma)


def apply_jpeg(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    quality = rng.randint(35, 60)
    ok, buf = cv2.imencode(
        ".jpg",
        cv2.cvtColor(arr, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, quality],
    )
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def transformed_meta(meta: dict, factor: float, condition: str) -> dict:
    out = json.loads(json.dumps(meta))
    out["controlled_condition"] = condition
    out["scale_factor"] = factor
    out["towers"] = all_towers()
    if factor != 1.0:
        for hero in out["heroes"]:
            hero["x"], hero["y"] = transform_point(hero["x"], hero["y"], factor)
            hero["w"] *= factor
            hero["h"] *= factor
            hero["size"] *= factor
        for item in out.get("occluders", []):
            item["x"], item["y"] = transform_point(item["x"], item["y"], factor)
            item["r"] *= factor
        for item in out.get("pings", []):
            item["x"], item["y"] = transform_point(item["x"], item["y"], factor)
            item["r"] *= factor
        for item in out["towers"]:
            item["x"], item["y"] = transform_point(item["x"], item["y"], factor)
            item["r"] *= factor
    return out


def transformed_labels(label_text: str, factor: float) -> str:
    if factor == 1.0:
        return label_text
    rows = []
    for line in label_text.strip().splitlines():
        cls_id, cx, cy, width, height = map(float, line.split())
        x, y = cx * 512.0, cy * 512.0
        x, y = transform_point(x, y, factor)
        rows.append(
            f"{int(cls_id)} {x / 512.0:.6f} {y / 512.0:.6f} "
            f"{width * factor:.6f} {height * factor:.6f}"
        )
    return "\n".join(rows) + ("\n" if rows else "")


def make_condition(
    source_root: Path,
    out_root: Path,
    split: str,
    condition: str,
    seed: int,
) -> dict:
    image_dir = source_root / "images" / split
    label_dir = source_root / "labels" / split
    meta_dir = source_root / "meta" / split
    files = sorted(image_dir.glob("*.png"))
    out_img = out_root / "images" / condition
    out_lbl = out_root / "labels" / condition
    out_meta = out_root / "meta" / condition
    for directory in (out_img, out_lbl, out_meta):
        directory.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    scales = []
    for index, image_path in enumerate(files):
        sample_id = image_path.stem
        rng = random.Random(seed + index * 9973)
        arr = np.asarray(Image.open(image_path).convert("RGB"))
        factor = 1.0

        if condition in ("color", "all"):
            arr = apply_color(arr, rng)
        if condition in ("scale", "all"):
            factor = rng.uniform(0.90, 1.08)
            arr = apply_scale(arr, factor)
            scales.append(factor)
        if condition in ("blur", "all"):
            arr = apply_blur(arr, rng)
        if condition in ("jpeg", "all"):
            arr = apply_jpeg(arr, rng)

        Image.fromarray(arr).save(out_img / image_path.name)
        label_text = (label_dir / f"{sample_id}.txt").read_text(encoding="utf-8")
        (out_lbl / f"{sample_id}.txt").write_text(
            transformed_labels(label_text, factor), encoding="utf-8"
        )
        meta = json.loads((meta_dir / f"{sample_id}.json").read_text(encoding="utf-8"))
        meta_out = transformed_meta(meta, factor, condition)
        (out_meta / f"{sample_id}.json").write_text(
            json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        manifest_rows.append(
            {
                "sample_id": sample_id,
                "path": f"images/{condition}/{image_path.name}",
                "group_id": meta["group_id"],
                "split": condition,
                "source": "controlled_degraded",
            }
        )

    manifest_path = out_root / f"manifest_{condition}.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["sample_id", "path", "group_id", "split", "source"]
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    return {
        "condition": condition,
        "frames": len(files),
        "scale_min": min(scales) if scales else None,
        "scale_max": max(scales) if scales else None,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()

    source_root = Path(args.source_root).resolve()
    out_root = Path(args.out).resolve()
    reports = []
    for condition in CONDITIONS:
        report = make_condition(
            source_root, out_root, args.split, condition, args.seed
        )
        reports.append(report)
        print(json.dumps(report, ensure_ascii=False))

    summary = {
        "source_root": str(source_root),
        "split": args.split,
        "seed": args.seed,
        "conditions": reports,
    }
    (out_root / "controlled_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
