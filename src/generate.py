"""合成小地图生成器：以 DataDragon 素材绘制 512×512 小地图帧，并输出 YOLO 标签与逐帧元数据。

每帧随机放置 10 名英雄（5v5），叠加队伍色边框、防御塔、眼位、兵线与信号标记，按 0–3 级随机遮挡。
遮挡等级 3（完全覆盖）的英雄不写入标签，仅记录在 meta 中，评测时按忽略区域处理。

用法示例:
  python src/generate.py --config configs/baseline.yaml --split train --seed 42
"""
import argparse
import csv
import json
import os
import random

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw

BLUE = (40, 130, 255)
RED = (255, 70, 70)
BLUE_TEAM = 0
# 召唤师峡谷蓝方防御塔近似坐标（512×512 画布），红方按中心对称镜像
BLUE_TOWERS = [
    (85, 300), (85, 215), (115, 150),      # 上路
    (150, 362), (215, 297), (285, 227),    # 中路
    (212, 445), (265, 445), (330, 440),    # 下路
    (90, 425), (85, 400),                  # 基地塔
]
BASE_CENTERS = [(62, 450), (450, 62)]


def load_assets(raw_dir):
    meta = json.load(open(os.path.join(raw_dir, "assets_meta.json"), encoding="utf-8"))
    champs = meta["champions"]
    transformers = meta["transformers"]
    regular = [c for c in champs if c not in transformers]
    classes = regular + ["other"]
    cls_index = {c: i for i, c in enumerate(classes)}
    icons = {}
    for c in champs:
        im = Image.open(os.path.join(raw_dir, "champion", f"{c}.png")).convert("RGBA")
        icons[c] = im
    base = Image.open(os.path.join(raw_dir, "map", "map11.png")).convert("RGB")
    if base.size != (512, 512):
        base = base.resize((512, 512), Image.LANCZOS)
    return classes, cls_index, icons, transformers, base, meta


def walkable_mask(base):
    arr = np.asarray(base).astype(np.int32)
    s = arr.sum(axis=2)
    m = (s > 90).astype(np.uint8) * 255
    # 排除基地建筑（青灰色）与黑色墙体，仅保留可行走地面、河道与野区
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    base_col = (g > r + 12) & (b > r + 12) & (r > 60)
    m[base_col] = 0
    for cx, cy in BASE_CENTERS:
        cv2.circle(m, (cx, cy), 88, 0, -1)
    m = cv2.erode(m, np.ones((21, 21), np.uint8))
    return m


def circle_icon(icon, size, team, rng):
    """圆形裁切头像 + 队伍色环。返回 RGBA 图像。"""
    s = int(size)
    ring = rng.choice([1, 2])
    d = s + 2 * ring + 2
    im = Image.new("RGBA", (d, d), (0, 0, 0, 0))
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, s - 1, s - 1), fill=255)
    face = icon.resize((s, s), Image.LANCZOS)
    col = BLUE if team == BLUE_TEAM else RED
    ring_im = Image.new("RGBA", (d, d), col + (255,))
    ring_mask = Image.new("L", (d, d), 0)
    ImageDraw.Draw(ring_mask).ellipse((0, 0, d - 1, d - 1), fill=255)
    ImageDraw.Draw(ring_mask).ellipse((ring, ring, d - 1 - ring, d - 1 - ring), fill=0)
    im.paste(ring_im, (0, 0), ring_mask)
    im.paste(face, (ring + 1, ring + 1), mask)
    return im


def sample_positions(mask, n, rng, min_dist=12, tries=400):
    ys, xs = np.nonzero(mask)
    pts = []
    for _ in range(tries):
        if len(pts) >= n:
            break
        i = rng.randrange(len(xs))
        p = (int(xs[i]), int(ys[i]))
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 >= min_dist ** 2 for q in pts):
            pts.append(p)
    while len(pts) < n:
        pts.append((rng.randint(40, 470), rng.randint(40, 470)))
    return pts


def draw_scene(base, towers, wards, minions, pings):
    im = base.copy()
    d = ImageDraw.Draw(im)
    for x, y, team in towers:
        col = BLUE if team == BLUE_TEAM else RED
        d.rectangle((x - 5, y - 5, x + 5, y + 5), fill=col, outline=(20, 20, 20))
    for x, y in minions:
        d.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(200, 200, 210))
    for x, y in wards:
        d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(255, 230, 90), outline=(60, 60, 60))
    for x, y, r, col in pings:
        overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        od.ellipse((x - r, y - r, x + r, y + r), fill=col + (150,), outline=col + (255,), width=2)
        im = Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")
    return im


def paste_occluder(im, x, y, radius, kind, rng):
    """在 (x, y) 处叠加遮挡物，半径与头像相当。"""
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    r = max(int(radius), 4)
    if kind == "ping":
        col = rng.choice([(255, 210, 0), (0, 220, 120), (200, 60, 255), (255, 120, 0)])
        d.ellipse((x - r, y - r, x + r, y + r), fill=col + (235,), outline=col + (255,), width=2)
    elif kind == "ward":
        d.ellipse((x - r, y - r, x + r, y + r), fill=(255, 230, 90, 255), outline=(60, 60, 60, 255), width=2)
    else:
        col = rng.choice([BLUE, RED])
        d.rectangle((x - r, y - r, x + r, y + r), fill=col + (255,), outline=(20, 20, 20, 255), width=1)
    return Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")


def degrade(im, rng):
    """模拟录屏压缩、模糊、界面缩放与色调偏移，构造域偏移样本。"""
    arr = np.asarray(im)
    # 色调与亮度偏移
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-8, 8)) % 180
    hsv[..., 1] *= rng.uniform(0.85, 1.1)
    hsv[..., 2] *= rng.uniform(0.8, 1.15)
    arr = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
    # 界面缩放不一致：整体缩放后裁回 512
    f = rng.uniform(0.9, 1.08)
    h, w = arr.shape[:2]
    nh, nw = int(h * f), int(w * f)
    rs = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    if f < 1:
        pad = np.zeros_like(arr)
        oy, ox = (h - nh) // 2, (w - nw) // 2
        pad[oy:oy + nh, ox:ox + nw] = rs
        arr = pad
    else:
        oy, ox = (nh - h) // 2, (nw - w) // 2
        arr = rs[oy:oy + h, ox:ox + w]
    # 模糊
    sigma = rng.uniform(0.4, 1.0)
    arr = cv2.GaussianBlur(arr, (0, 0), sigma)
    # JPEG 压缩
    q = rng.randint(35, 60)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    arr = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return Image.fromarray(arr), f


def generate_split(cfg, split, seed, occlusion, degrade_flag, out_root, assets, classes, cls_index):
    classes_, cls_index_, icons, transformers, base, meta = assets
    rng = random.Random(seed)
    mask = walkable_mask(base)
    n_scenes = cfg["splits"][split]["scenes"]
    fpf = cfg["frames_per_scene"]
    img_dir = os.path.join(out_root, "images", split)
    lbl_dir = os.path.join(out_root, "labels", split)
    meta_dir = os.path.join(out_root, "meta", split)
    for d in (img_dir, lbl_dir, meta_dir):
        os.makedirs(d, exist_ok=True)
    prob = cfg["occlusion_prob"][occlusion]
    size_range = cfg["icon_size"]
    manifest_rows = []
    counters = {"frames": 0, "heroes": 0, "ignored_full_occlusion": 0, "occ_levels": [0, 0, 0, 0]}
    towers_all = [(x, y, BLUE_TEAM) for x, y in BLUE_TOWERS] + [(512 - x, 512 - y, 1) for x, y in BLUE_TOWERS]

    for s in range(n_scenes):
        group_id = f"scene_{seed}_{split}_{s:04d}"
        # 场景固定：本场景的英雄阵容与初始位置，后续帧做随机游走，模拟相邻帧相似
        champs = rng.sample([c for c in icons], 10)
        teams = [BLUE_TEAM] * 5 + [1] * 5
        rng.shuffle(teams)
        pos = sample_positions(mask, 10, rng)
        sizes = [rng.uniform(*size_range) for _ in range(10)]
        pings = [(rng.randint(40, 470), rng.randint(40, 470), rng.randint(16, 26),
                  rng.choice([(255, 210, 0), (0, 220, 120), (200, 60, 255), (255, 120, 0)])) for _ in range(rng.randint(0, 4))]
        for f in range(fpf):
            im = draw_scene(base, towers_all,
                            [(rng.randint(30, 480), rng.randint(30, 480)) for _ in range(rng.randint(0, 6))],
                            [(rng.randint(60, 450), rng.randint(60, 450)) for _ in range(rng.randint(8, 30))],
                            pings)
            heroes = []
            occluders = []  # 记录遮挡物位置，供错误分析使用
            order = list(range(10))
            rng.shuffle(order)
            for i in order:
                x, y = pos[i]
                size = int(round(sizes[i]))
                icon = circle_icon(icons[champs[i]], size, teams[i], rng)
                d = icon.size[0]
                im.paste(icon, (x - d // 2, y - d // 2), icon)
                lvl = rng.choices([0, 1, 2, 3], weights=prob)[0] if occlusion != "none" else 0
                R = size / 2
                if lvl > 0:
                    off = {1: 1.1 * R, 2: 0.5 * R, 3: 0.0}[lvl] * rng.choice([1, -1])
                    ang = rng.uniform(0, 2 * np.pi)
                    ox, oy = x + off * np.cos(ang), y + off * np.sin(ang)
                    kind = rng.choice(["ping", "ward", "tower"])
                    occl_d = max(int(R * 2 * rng.uniform(0.95, 1.15)), 6)
                    im = paste_occluder(im, int(round(ox)), int(round(oy)), occl_d // 2, kind, rng)
                    occluders.append({"x": ox, "y": oy, "r": occl_d / 2, "kind": kind, "hero": i})
                cls_name = "other" if champs[i] in transformers else champs[i]
                heroes.append({"name": champs[i], "cls": cls_index[cls_name], "team": teams[i],
                               "x": x, "y": y, "w": size, "h": size, "occ_level": lvl,
                               "size": size})
                counters["heroes"] += 1
                counters["occ_levels"][lvl] += 1
            if degrade_flag:
                im, f_scale = degrade(im, rng)
                for h in heroes:  # 居中缩放后框同步：p' = (p - 256) * f + 256
                    h["x"] = (h["x"] - 256) * f_scale + 256
                    h["y"] = (h["y"] - 256) * f_scale + 256
                    h["w"] *= f_scale
                    h["h"] *= f_scale
            sid = f"syn_{split}_{s:04d}_{f:02d}"
            im.save(os.path.join(img_dir, sid + ".png"))
            with open(os.path.join(lbl_dir, sid + ".txt"), "w", encoding="utf-8") as fo:
                for h in heroes:
                    if h["occ_level"] == 3:
                        counters["ignored_full_occlusion"] += 1
                        continue
                    cx, cy, bw, bh = h["x"] / 512, h["y"] / 512, h["w"] / 512, h["h"] / 512
                    fo.write(f"{h['cls']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            with open(os.path.join(meta_dir, sid + ".json"), "w", encoding="utf-8") as fo:
                json.dump({"sample_id": sid, "group_id": group_id, "split": split,
                           "source": "synth_degraded" if degrade_flag else "synth",
                           "data_version": meta["version"], "heroes": heroes,
                           "occluders": occluders, "pings": [{"x": p[0], "y": p[1], "r": p[2]} for p in pings]}, fo, ensure_ascii=False)
            manifest_rows.append({"sample_id": sid, "path": f"images/{split}/{sid}.png",
                                  "group_id": group_id, "split": split,
                                  "source": "synth_degraded" if degrade_flag else "synth"})
            counters["frames"] += 1
            # 随机游走，保持相邻帧相似
            for i in range(10):
                nx = min(max(pos[i][0] + rng.randint(-6, 6), 30), 482)
                ny = min(max(pos[i][1] + rng.randint(-6, 6), 30), 482)
                if mask[ny, nx]:  # 仅在可行走区域内游走
                    pos[i] = (nx, ny)
    mpath = os.path.join(out_root, f"manifest_{split}.csv")
    with open(mpath, "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=["sample_id", "path", "group_id", "split", "source"])
        w.writeheader()
        w.writerows(manifest_rows)
    return counters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--occlusion", default="graded", choices=["none", "graded"])
    ap.add_argument("--degrade", action="store_true", help="生成域偏移（模拟录屏退化）样本")
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--raw", default="data/raw")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    assets = load_assets(args.raw)
    classes, cls_index = assets[0], assets[1]
    os.makedirs(args.out, exist_ok=True)
    json.dump({"classes": classes, "transformers": assets[3], "data_version": assets[5]["version"]},
              open(os.path.join(args.out, "classes.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    split = args.split
    out_root = args.out
    c = generate_split(cfg, split, args.seed, args.occlusion, args.degrade, out_root, assets, classes, cls_index)
    print(split, "occlusion=", args.occlusion, "degrade=", args.degrade, c)


if __name__ == "__main__":
    main()
