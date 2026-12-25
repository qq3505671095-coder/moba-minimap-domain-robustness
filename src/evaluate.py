"""评测脚本：读取预测 json 与 YOLO 标签，计算 mAP@0.5、mAP@0.5:0.95、中心点误差、延迟与错误类型占比。

所有模型（模板匹配、YOLO、RT-DETR）的表格数字均由本脚本输出，保证口径一致。

用法: python src/evaluate.py --pred runs/A_baseline/pred_test.json --out runs/A_baseline/metrics_test.json
"""
import argparse
import json
import os

import numpy as np

from predict import nms_xyxy  # noqa: F401  (统一工具)

OTHER = "other"


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def load_gt(root, split, sid):
    lbl = os.path.join(root, "labels", split, sid + ".txt")
    meta = json.load(open(os.path.join(root, "meta", split, sid + ".json"), encoding="utf-8"))
    gt, ign, info = [], [], []
    lines = open(lbl, encoding="utf-8").read().strip().splitlines() if os.path.exists(lbl) else []
    k = 0
    for h in meta["heroes"]:
        box = [h["x"] - h["w"] / 2, h["y"] - h["h"] / 2, h["x"] + h["w"] / 2, h["y"] + h["h"] / 2]
        if h["occ_level"] == 3:
            ign.append(box)
            continue
        c, cx, cy, w, hh = map(float, lines[k].split())
        k += 1
        gt.append([c, *box])
        info.append(h)
    return np.array(gt, dtype=np.float64).reshape(-1, 5), np.array(ign, dtype=np.float64).reshape(-1, 4), info


def ap_101(tp, fp, n_gt):
    if n_gt == 0:
        return None
    cum_tp, cum_fp = np.cumsum(tp), np.cumsum(fp)
    recall = cum_tp / n_gt
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
    r = np.concatenate([[0], recall, [1]])
    p = np.concatenate([[1], prec, [0]])
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    grid = np.linspace(0, 1, 101)
    idx = np.searchsorted(r, grid, side="left")
    return float(np.mean(p[np.clip(idx, 0, len(p) - 1)]))


def eval_map(gt_all, pr_all, thr):
    """gt_all[sid] = (N,5) cls+box; pr_all[sid] = (M,6) cls+conf+box"""
    classes = sorted(set(int(c) for g in gt_all.values() for c in g[:, 0]))
    per_img_tp, per_img_fp = {}, {}
    for sid in gt_all:
        g, p = gt_all[sid], pr_all.get(sid, np.zeros((0, 6)))
        tp = np.zeros(len(p)); fp = np.zeros(len(p)); matched = np.zeros(len(g), bool)
        if len(p):
            order = np.argsort(-p[:, 1])
            m = iou_matrix(p[:, 2:], g[:, 1:])
            for i in order:
                cands = np.where((g[:, 0] == p[i, 0]) & ~matched)[0]
                if len(cands):
                    j = cands[np.argmax(m[i, cands])]
                    if m[i, j] >= thr:
                        tp[i] = 1; matched[j] = True
                if not tp[i]:
                    fp[i] = 1
        per_img_tp[sid], per_img_fp[sid] = tp, fp
    aps = []
    for c in classes:
        confs, tps, fps = [], [], []
        for sid in gt_all:
            p = pr_all.get(sid, np.zeros((0, 6)))
            sel = p[:, 0] == c
            confs.append(p[sel, 1]); tps.append(per_img_tp[sid][sel]); fps.append(per_img_fp[sid][sel])
        confs = np.concatenate(confs); tps = np.concatenate(tps); fps = np.concatenate(fps)
        n_gt = int(sum((g[:, 0] == c).sum() for g in gt_all.values()))
        order = np.argsort(-confs)
        ap = ap_101(tps[order], fps[order], n_gt)
        if ap is not None:
            aps.append(ap)
    return float(np.mean(aps)), per_img_tp, per_img_fp


def center_error(gt_all, pr_all, conf=0.25):
    errs = []
    for sid, g in gt_all.items():
        p = pr_all.get(sid, np.zeros((0, 6)))
        p = p[p[:, 1] >= conf]
        if not len(p):
            continue
        m = iou_matrix(p[:, 2:], g[:, 1:])
        used = set()
        for i in range(len(p)):
            cands = [j for j in range(len(g)) if j not in used and g[j, 0] == p[i, 0]]
            if not cands:
                continue
            j = max(cands, key=lambda j: m[i, j])
            if m[i, j] >= 0.5:
                used.add(j)
                errs.append(np.hypot((p[i, 2] + p[i, 4]) / 2 - (g[j, 1] + g[j, 3]) / 2,
                                     (p[i, 3] + p[i, 5]) / 2 - (g[j, 2] + g[j, 4]) / 2))
    return (float(np.mean(errs)), float(np.std(errs)), len(errs)) if errs else (None, None, 0)


def team_from_ring(im, box):
    """按预测框外环像素判别队伍：蓝方环为蓝色，红方环为红色。"""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    r = max((box[2] - box[0]) / 2 + 1.5, 3)
    blue = red = 0
    for k in range(24):
        ang = 2 * np.pi * k / 24
        x, y = int(round(cx + r * np.cos(ang))), int(round(cy + r * np.sin(ang)))
        if 0 <= x < im.shape[1] and 0 <= y < im.shape[0]:
            b_, g_, r_ = [int(v) for v in im[y, x]]
            if b_ > r_ + 60 and b_ > 120:
                blue += 1
            elif r_ > b_ + 60 and r_ > 120:
                red += 1
    return 0 if blue >= red else 1


def error_analysis(gt_all, pr_all, info_all, meta_all, root, split, conf=0.25):
    import cv2
    img_dir = os.path.join(root, "images", split)
    counts = {"小目标漏检": 0, "遮挡漏检": 0, "类别混淆": 0, "变形英雄混淆": 0, "队伍色误判": 0,
              "遮挡/干扰物误检": 0, "背景误检": 0}
    n_correct = 0
    for sid, g in gt_all.items():
        p = pr_all.get(sid, np.zeros((0, 6)))
        p = p[p[:, 1] >= conf]
        im = cv2.imread(os.path.join(img_dir, sid + ".png"))
        m = iou_matrix(p[:, 2:], g[:, 1:]) if len(p) else np.zeros((0, len(g)))
        used_p, used_g = set(), set()
        pairs = []
        if len(p):
            flat = [(m[i, j], i, j) for i in range(len(p)) for j in range(len(g))]
            for v, i, j in sorted(flat, reverse=True):
                if v < 0.5:
                    break
                if i in used_p or j in used_g:
                    continue
                used_p.add(i); used_g.add(j); pairs.append((i, j))
        other_cls = None
        for i, j in pairs:
            h = info_all[sid][j]
            if p[i, 0] != g[j, 0]:
                if h["name"] in TRANSFORMERS:
                    counts["变形英雄混淆"] += 1
                else:
                    counts["类别混淆"] += 1
                continue
            if team_from_ring(im, p[i, 2:]) != h["team"]:
                counts["队伍色误判"] += 1
            else:
                n_correct += 1
        for j in range(len(g)):
            if j in used_g:
                continue
            counts["遮挡漏检" if info_all[sid][j]["occ_level"] >= 1 else "小目标漏检"] += 1
        occ = meta_all[sid].get("occluders", []) + [{"x": t[0], "y": t[1], "r": 7} for t in TOWERS]
        for i in range(len(p)):
            if i in used_p:
                continue
            cx, cy = (p[i, 2] + p[i, 4]) / 2, (p[i, 3] + p[i, 5]) / 2
            near = any((cx - o["x"]) ** 2 + (cy - o["y"]) ** 2 <= (o["r"] + 4) ** 2 for o in occ)
            counts["遮挡/干扰物误检" if near else "背景误检"] += 1
    total = sum(counts.values())
    shares = {k: (v / total if total else 0.0) for k, v in counts.items()}
    return {"counts": counts, "shares": shares, "n_errors": total, "n_correct": n_correct}


TOWERS = [(x, y) for x, y in [(85, 300), (85, 215), (115, 150), (150, 362), (215, 297), (285, 227),
                               (212, 445), (265, 445), (330, 440), (90, 425), (85, 400)]] + \
         [(512 - x, 512 - y) for x, y in [(85, 300), (85, 215), (115, 150), (150, 362), (215, 297), (285, 227),
                                          (212, 445), (265, 445), (330, 440), (90, 425), (85, 400)]]
TRANSFORMERS = ["Elise", "Jayce", "Nidalee", "Shyvana", "Gnar", "Kled", "Neeko", "Viego"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pj = json.load(open(args.pred, encoding="utf-8"))
    root, split = pj["root"], pj["split"]
    gt_all, pr_all, info_all, meta_all = {}, {}, {}, {}
    for sid, plist in pj["preds"].items():
        g, ign, info = load_gt(root, split, sid)
        p = np.array(plist, dtype=np.float64).reshape(-1, 6)
        if len(ign) and len(p):  # 忽略区域（完全遮挡）内的预测不计入 FP
            m = iou_matrix(p[:, 2:], ign)
            p = p[m.max(axis=1) < 0.3]
        gt_all[sid], pr_all[sid], info_all[sid] = g, p, info
        meta_all[sid] = json.load(open(os.path.join(root, "meta", split, sid + ".json"), encoding="utf-8"))
    m50, _, _ = eval_map(gt_all, pr_all, 0.5)
    m5095 = float(np.mean([eval_map(gt_all, pr_all, t)[0] for t in np.arange(0.5, 1.0, 0.05)]))
    ce_mean, ce_std, n_ce = center_error(gt_all, pr_all)
    ea = error_analysis(gt_all, pr_all, info_all, meta_all, root, split)
    out = {"pred": args.pred, "root": root, "split": split, "imgsz": pj["imgsz"], "slices": pj.get("slices", 1),
           "mAP50": round(m50, 4), "mAP50-95": round(m5095, 4),
           "center_err_px": {"mean": round(ce_mean, 3) if ce_mean is not None else None,
                             "std": round(ce_std, 3) if ce_std is not None else None, "n": n_ce},
           "latency_ms": pj["latency_ms"], "n_gt": int(sum(len(g) for g in gt_all.values())),
           "n_pred": int(sum(len(p) for p in pr_all.values())), "error_analysis": ea}
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k not in ("error_analysis",)}, ensure_ascii=False))
    print(json.dumps(ea, ensure_ascii=False))


if __name__ == "__main__":
    main()
