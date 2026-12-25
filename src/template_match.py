"""模板匹配基线：多尺度滑窗比对英雄图标模板，无需训练。

输出与 predict.py 相同格式的预测 json，再由 evaluate.py 统一评测。
用法: python src/template_match.py --split test --root data/synth --out runs/tm/pred_test.json
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import fft

from predict import nms_xyxy

FFT_WORKERS = max(1, min(4, (os.cpu_count() or 4) - 4))  # 限制线程数，避免与训练的数据加载争抢 CPU


def load_templates(raw_dir, sizes=(18, 20, 22)):
    meta = json.load(open(os.path.join(raw_dir, "assets_meta.json"), encoding="utf-8"))
    # 与 generate.py 的类别顺序一致：常规英雄按名称排序，变形英雄归入末尾的 other 类
    classes = [c for c in meta["champions"] if c not in meta["transformers"]] + ["other"]
    templates = []  # (cls, size, tmpl_bgr)
    for c in meta["champions"]:
        cls = classes.index("other") if c in meta["transformers"] else classes.index(c)
        im = Image.open(os.path.join(raw_dir, "champion", f"{c}.png")).convert("RGBA")
        for s in sizes:
            mask = Image.new("L", (s, s), 0)
            ImageDraw.Draw(mask).ellipse((0, 0, s - 1, s - 1), fill=255)
            face = im.resize((s, s), Image.LANCZOS)
            bg = Image.new("RGBA", (s, s), (0, 0, 0, 255))
            bg.paste(face, (0, 0), mask)
            arr = cv2.cvtColor(np.asarray(bg.convert("RGB")), cv2.COLOR_RGB2BGR)
            templates.append((cls, s, arr))
    return templates


class TemplateMatcher:
    """多尺度归一化互相关模板匹配（FFT 批量实现，等价于 cv2.TM_CCOEFF_NORMED 的滑窗计算）。"""

    def __init__(self, templates, size=512):
        self.size = size
        self.by_size = {}
        for cls, s, t in templates:
            z = t.astype(np.float64)
            z = z - z.mean(axis=(0, 1), keepdims=True)  # 每个通道零均值，与 cv2.TM_CCOEFF_NORMED 一致
            pad = np.zeros((size, size, 3), np.float32)
            pad[:s, :s] = z
            self.by_size.setdefault(s, []).append((cls, float(np.sqrt((z ** 2).sum())), fft.rfft2(pad, axes=(0, 1))))
        for s, lst in self.by_size.items():
            clss = np.array([c for c, _, _ in lst])
            tnorm = np.array([n for _, n, _ in lst], np.float32)
            Ft = np.stack([f for _, _, f in lst])  # (K, size, size//2+1, 3)
            self.by_size[s] = (clss, tnorm, np.conj(Ft))

    def match(self, im_bgr, thr=0.5):
        img = im_bgr.astype(np.float64)
        img = (img - img.mean(axis=(0, 1), keepdims=True)).astype(np.float32)  # 去均值以保证 float32 精度
        Fi = fft.rfft2(img, axes=(0, 1))
        H, W = img.shape[:2]
        cands = []
        for s, (clss, tnorm, Ftc) in self.by_size.items():
            n_out = H - s + 1
            ones = (s, s)
            sum_sq = sum(cv2.boxFilter(img[..., c], -1, ones, normalize=False, borderType=cv2.BORDER_CONSTANT, anchor=(0, 0)) ** 2 for c in range(3))
            sq_i = sum(cv2.boxFilter(img[..., c] ** 2, -1, ones, normalize=False, borderType=cv2.BORDER_CONSTANT, anchor=(0, 0)) for c in range(3))
            var_i = np.maximum(sq_i - sum_sq / (s * s), 0.0)[:n_out, :n_out]  # 每通道窗口方差之和
            valid = var_i > 1.0  # 常量区域（黑色墙体）方差为 0，直接置零避免数值放大
            denom = np.sqrt(np.maximum(var_i, 1.0))[None] * tnorm[:, None, None]
            prods = (Fi[None] * Ftc).sum(axis=3)  # (K, H, W//2+1)，通道在频域内先求和
            corr = fft.irfft2(prods, s=(H, W), axes=(1, 2), workers=FFT_WORKERS)[:, :n_out, :n_out]
            res = np.where(valid[None], corr / denom, 0.0)
            for k in range(len(clss)):
                r = res[k]
                dil = cv2.dilate(r, np.ones((5, 5), np.uint8))
                ys, xs = np.where((r >= thr) & (r >= dil - 1e-6))
                for y, x in zip(ys, xs):
                    cands.append([int(clss[k]), float(r[y, x]), int(x), int(y), int(x) + s, int(y) + s])
        return np.array(cands) if cands else np.zeros((0, 6))



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--root", default="data/synth")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--warmup", type=int, default=20)
    args = ap.parse_args()
    templates = load_templates(args.raw)
    matcher = TemplateMatcher(templates)
    img_dir = os.path.join(args.root, "images", args.split)
    names = sorted(f for f in os.listdir(img_dir) if f.endswith(".png"))
    preds, lat = {}, []
    for k, nm in enumerate(names):
        im = cv2.imread(os.path.join(img_dir, nm))
        t0 = time.perf_counter()
        a = matcher.match(im, args.thr)
        ms = (time.perf_counter() - t0) * 1000
        if k >= args.warmup:
            lat.append(ms)
        preds[nm[:-4]] = a.round(4).tolist()
    lat_ms = {"median": float(np.median(lat)), "mean": float(np.mean(lat)), "p95": float(np.percentile(lat, 95)),
              "n": len(lat), "device": "cpu"}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"weights": "template_matching", "split": args.split, "root": args.root, "imgsz": 512,
               "slices": 1, "conf": args.thr, "latency_ms": lat_ms, "preds": preds},
              open(args.out, "w", encoding="utf-8"))
    print("saved", args.out, lat_ms)


if __name__ == "__main__":
    main()
