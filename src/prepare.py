"""合并各子集清单为 manifest_split.csv，断言 group_id 互斥，并做 dHash 近重复检查。

用法: python src/prepare.py --root data
输出: data/manifests/manifest_split.csv、data/manifests/prepare_report.json
"""
import argparse
import csv
import hashlib
import json
import os
import random

import numpy as np
from PIL import Image

SOURCES = [
    ("synth", "synth"),
    ("synth_degraded", "synth_degraded"),
]


def dhash(im, size=8):
    g = np.asarray(im.convert("L").resize((size + 1, size), Image.LANCZOS)).astype(np.int16)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten())


def hamming(a, b):
    return int(np.unpackbits(a ^ b).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--dup-threshold", type=int, default=4, help="dHash 汉明距离阈值（仅作诊断）")
    ap.add_argument("--pos-threshold", type=float, default=6.0, help="英雄中心匹配距离阈值（像素）")
    ap.add_argument("--min-match", type=int, default=8, help="匹配英雄数达到该值即视为近重复帧")
    args = ap.parse_args()
    rows = []
    for sub, src in SOURCES:
        root = os.path.join(args.root, sub)
        if not os.path.isdir(root):
            continue
        for f in sorted(os.listdir(root)):
            if f.startswith("manifest_") and f.endswith(".csv"):
                with open(os.path.join(root, f), encoding="utf-8") as fo:
                    for r in csv.DictReader(fo):
                        r["path"] = f"{sub}/{r['path']}"
                        rows.append(r)
    # 组互斥断言
    groups = {}
    for r in rows:
        groups.setdefault(r["split"], set()).add(r["group_id"])
    splits = sorted(groups)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            inter = groups[splits[i]] & groups[splits[j]]
            assert not inter, f"group_id 泄漏: {splits[i]} ∩ {splits[j]} = {inter}"
    # 近重复检查：训练集与各测试集之间抽样比对。
    # 固定底图使 dHash 失效（任意两帧的汉明距离都很小），因此以英雄中心点集合判定：
    # 两帧中匹配距离 ≤ pos_thr 像素的英雄数 ≥ min_match 视为近重复。
    rng = random.Random(0)
    by_split = {}
    for r in rows:
        by_split.setdefault(r["split"], []).append(r)
    def sample(split, n=100):
        return rng.sample(by_split[split], min(n, len(by_split[split])))
    def centers(r):
        sub = r["path"].split("/")[0]
        m = json.load(open(os.path.join(args.root, sub, "meta", r["split"], r["sample_id"] + ".json"), encoding="utf-8"))
        return np.array([[h["x"], h["y"]] for h in m["heroes"]], dtype=np.float64)
    def near_dup(a, b):
        d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
        return int((d.min(axis=1) <= args.pos_threshold).sum())
    dup_pairs = []
    ham = []
    n_pairs = 0
    test_splits = [s for s in by_split if s.startswith("test")]
    for ts in test_splits:
        for a in sample("train"):
            ca = centers(a)
            for b in sample(ts):
                n_pairs += 1
                if near_dup(ca, centers(b)) >= args.min_match:
                    dup_pairs.append((a["sample_id"], b["sample_id"]))
                if n_pairs % 50 == 0:  # dHash 仅作诊断，抽样计算
                    ham.append(hamming(dhash(Image.open(os.path.join(args.root, a["path"]))),
                                       dhash(Image.open(os.path.join(args.root, b["path"])))))
    out_dir = os.path.join(args.root, "manifests")
    os.makedirs(out_dir, exist_ok=True)
    mpath = os.path.join(out_dir, "manifest_split.csv")
    with open(mpath, "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=["sample_id", "path", "group_id", "split", "source"])
        w.writeheader()
        w.writerows(rows)
    digest = hashlib.sha256(open(mpath, "rb").read()).hexdigest()
    report = {
        "manifest": mpath,
        "sha256": digest,
        "n_samples": len(rows),
        "n_groups": {s: len(groups[s]) for s in splits},
        "frames": {s: len(by_split[s]) for s in splits},
        "near_duplicate_pairs_checked": n_pairs,
        "near_duplicate_hits": len(dup_pairs),
        "pos_threshold_px": args.pos_threshold,
        "min_match": args.min_match,
        "dhash_median_hamming_train_vs_test": float(np.median(ham)) if ham else None,
        "dhash_pairs_hamming_le_4": int(sum(1 for v in ham if v <= args.dup_threshold)),
        "dhash_pairs_sampled": len(ham),
    }
    json.dump(report, open(os.path.join(out_dir, "prepare_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if dup_pairs:
        print("WARNING: near-duplicate across splits:", dup_pairs[:10])


if __name__ == "__main__":
    main()
