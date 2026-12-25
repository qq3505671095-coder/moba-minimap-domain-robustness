"""检测结果可视化：(1) 对一个场景的连续帧推理并绘制框、类别与轨迹，输出 mp4；(2) 生成图 6-1 的结果样例图。

用法:
  python src/make_result_figure.py --weights runs/D_finetune/weights/best.pt --imgsz 1024 --out runs/D_finetune --pred runs/D_finetune/pred_test.json
"""
import argparse
import json
import os

import cv2
import numpy as np
from ultralytics import YOLO

from predict import to_array
from evaluate import load_gt, iou_matrix

# BGR 颜色：真值绿、正确预测蓝、错误预测红、重点标注黄
GREEN, BLUE, RED, YELLOW = (0, 200, 0), (255, 120, 0), (0, 0, 255), (0, 220, 255)


def draw(im, preds, gts, names, hit=None):
    """在 BGR 图像上绘制：真值绿框；预测蓝框（命中）或红框（未命中），并标类别名。hit 为与图中匹配一致的命中掩码。"""
    vis = im.copy()
    for c, x1, y1, x2, y2 in gts:  # 真值先用细绿线画在底层
        cv2.rectangle(vis, (int(x1) - 1, int(y1) - 1), (int(x2) + 1, int(y2) + 1), GREEN, 1)
    if hit is None:
        if len(preds) and len(gts):
            m = iou_matrix(np.asarray(preds)[:, 2:], np.asarray(gts)[:, 1:])
        else:
            m = np.zeros((len(preds), len(gts)))
        hit = np.array([len(gts) and m[i].max() >= 0.5 and gts[m[i].argmax(), 0] == c for i, (c, *_rest) in enumerate(preds)], dtype=bool)
    for i, (c, conf, x1, y1, x2, y2) in enumerate(preds):
        col = BLUE if hit[i] else RED
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 1)
        cv2.putText(vis, names[int(c)][:8], (int(x1), max(int(y1) - 2, 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.3, col, 1)
    return vis


def zoom_crop(im, cx, cy, size=170, zoom=2.4):
    x0, y0 = max(min(int(cx) - size // 2, im.shape[1] - size), 0), max(min(int(cy) - size // 2, im.shape[0] - size), 0)
    crop = im[y0:y0 + size, x0:x0 + size]
    return cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC), (x0, y0)


def shift(a, off, cols):
    a = np.array(a, dtype=np.float64).reshape(-1, 6 if cols == 6 else 5).copy()
    if len(a):
        xc = [2, 4] if cols == 6 else [1, 3]
        yc = [3, 5] if cols == 6 else [2, 4]
        a[:, xc] -= off[0]
        a[:, yc] -= off[1]
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--root", default="data/synth")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pred", default=None, help="predict.py 输出的预测 json；缺省时逐帧推理")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()
    model = YOLO(args.weights)
    classes = json.load(open(os.path.join(args.root, "classes.json"), encoding="utf-8"))["classes"]
    img_dir = os.path.join(args.root, "images", args.split)
    names = sorted(f[:-4] for f in os.listdir(img_dir) if f.endswith(".png"))
    preds_all = json.load(open(args.pred, encoding="utf-8"))["preds"] if args.pred else None

    def get_pred(sid, im):
        if preds_all is not None:
            p = np.array(preds_all[sid], dtype=np.float64).reshape(-1, 6)
            return p[p[:, 1] >= args.conf] if len(p) else p
        return to_array(model.predict(im, imgsz=args.imgsz, conf=args.conf, iou=0.7, verbose=False))

    # (1) 场景级轨迹视频：取 test 的第一个场景（10 帧），按类别连接相邻帧中心
    scene = [n for n in names if n.startswith("syn_test_0000")]
    trails, writer = {}, None
    for fi, sid in enumerate(scene):
        im = cv2.imread(os.path.join(img_dir, sid + ".png"))  # BGR
        p = get_pred(sid, im)
        for c, conf, x1, y1, x2, y2 in p:
            trails.setdefault(int(c), []).append(((x1 + x2) / 2, (y1 + y2) / 2, fi))
        vis = im.copy()
        for c, pts in trails.items():
            for i in range(1, len(pts)):
                if pts[i][2] == pts[i - 1][2] + 1:  # 只连接相邻帧
                    cv2.line(vis, (int(pts[i - 1][0]), int(pts[i - 1][1])), (int(pts[i][0]), int(pts[i][1])), (0, 200, 255), 1)
        g, _, _ = load_gt(args.root, args.split, sid)
        vis = draw(vis, p, g, classes)
        if writer is None:
            writer = cv2.VideoWriter(os.path.join(args.out, "demo_scene.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 2, (vis.shape[1], vis.shape[0]))
        writer.write(vis)
    if writer:
        writer.release()

    # (2) 图 6-1：上排两例正确检测，下排左为遮挡漏检、右为类别混淆；局部放大 2.4 倍
    good, miss, conf_err = [], [], []
    for sid in names[:300]:
        g, ign, info = load_gt(args.root, args.split, sid)
        if len(g) < 2:
            continue
        im = cv2.imread(os.path.join(img_dir, sid + ".png"))
        p = get_pred(sid, im)
        if len(ign) and len(p):  # 与评测口径一致：落在完全遮挡忽略区域内的预测不计入
            p = p[iou_matrix(p[:, 2:], ign).max(axis=1) < 0.3]
        m = iou_matrix(p[:, 2:], g[:, 1:]) if len(p) else np.zeros((0, len(g)))
        # 贪心匹配：按置信度从高到低，同类别且 IoU≥0.5 记为命中
        matched = np.zeros(len(g), bool)
        hit = np.zeros(len(p), bool) if len(p) else np.zeros(0, bool)
        wrong_cls = np.zeros(len(g), bool)
        for i in (np.argsort(-p[:, 1]) if len(p) else []):
            cands = np.where((g[:, 0] == p[i, 0]) & ~matched)[0]
            if len(cands) and m[i, cands].max() >= 0.5:
                j = cands[m[i, cands].argmax()]
                matched[j], hit[i] = True, True
        for i in np.where(~hit)[0] if len(p) else []:  # 未命中的预测若压在某个未匹配真值上，记为类别混淆
            near = np.where((m[i] >= 0.5) & ~matched)[0]
            if len(near):
                wrong_cls[near[0]] = True
        if matched.all() and hit.all() and len(good) < 6:
            # 英雄彼此靠近（密集、易混淆）的帧优先
            spread = np.abs(g[:, None, 1] - g[None, :, 1]).max() + np.abs(g[:, None, 2] - g[None, :, 2]).max()
            good.append((spread, im, p, g, hit))
        if (~matched).any() and len(miss) < 1:
            j = int(np.where(~matched)[0][0])
            if info[j]["occ_level"] > 0:
                miss.append((im, p, g, j, "miss", hit))
        if wrong_cls.any() and len(conf_err) < 1:
            j = int(np.where(wrong_cls)[0][0])
            conf_err.append((im, p, g, j, "cls", hit))

    tiles, notes = [], []
    good = sorted(good, key=lambda t: t[0])[:2]
    for _, im, p, g, hit in good:
        cx, cy = g[:, 1:3].mean(0)
        crop, off = zoom_crop(im, cx, cy)
        crop = draw(crop, shift(p, off, 6), shift(g, off, 5), classes, hit)
        tiles.append(crop); notes.append("correct")
    for im, p, g, j, kind, hit in miss + conf_err:
        cx, cy = (g[j, 1] + g[j, 3]) / 2, (g[j, 2] + g[j, 4]) / 2
        crop, off = zoom_crop(im, cx, cy)
        crop = draw(crop, shift(p, off, 6), shift(g, off, 5), classes, hit)
        box = shift(g[j:j + 1], off, 5)[0]
        cv2.rectangle(crop, (int(box[1]) - 2, int(box[2]) - 2), (int(box[3]) + 2, int(box[4]) + 2), YELLOW, 2)
        label = f"missed: {classes[int(g[j, 0])]}" if kind == "miss" else f"confused: gt {classes[int(g[j, 0])]}"
        cv2.putText(crop, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, YELLOW, 2)
        tiles.append(crop); notes.append(kind)
    if len(tiles) == 4:
        h = min(t.shape[0] for t in tiles); w = min(t.shape[1] for t in tiles)
        tiles = [t[:h, :w] for t in tiles]
        fig = cv2.vconcat([cv2.hconcat(tiles[:2]), cv2.hconcat(tiles[2:])])
        cv2.imwrite(os.path.join(args.out, "fig_results.png"), fig)
        print("saved", os.path.join(args.out, "fig_results.png"), fig.shape, notes)
    else:
        print("not enough tiles", len(tiles))


if __name__ == "__main__":
    main()

