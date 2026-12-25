"""汇总受控退化实验，并补充置信区间、阈值、校准与类别混淆分析。

输出:
  experiments/controlled_metrics.json
  experiments/controlled_metrics.csv
  experiments/detailed_analysis.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import (  # noqa: E402
    ap_101,
    center_error,
    eval_map,
    iou_matrix,
    load_gt,
)

CONDITIONS = ("clean", "color", "scale", "blur", "jpeg", "all")


def filter_ignore(predictions: np.ndarray, ignore: np.ndarray) -> np.ndarray:
    if len(ignore) and len(predictions):
        matrix = iou_matrix(predictions[:, 2:], ignore)
        predictions = predictions[matrix.max(axis=1) < 0.3]
    return predictions


def load_predictions(root: Path, split: str, pred_path: Path):
    payload = json.loads(pred_path.read_text(encoding="utf-8"))
    gt_all, pr_all, info_all, meta_all = {}, {}, {}, {}
    for sid, pred_list in payload["preds"].items():
        gt, ignore, info = load_gt(str(root), split, sid)
        pred = np.array(pred_list, dtype=np.float64).reshape(-1, 6)
        pred = filter_ignore(pred, ignore)
        gt_all[sid] = gt
        pr_all[sid] = pred
        info_all[sid] = info
        meta_all[sid] = json.loads(
            (root / "meta" / split / f"{sid}.json").read_text(encoding="utf-8")
        )
    return gt_all, pr_all, info_all, meta_all


def summarize(gt_all, pr_all, info_all, meta_all):
    m50, _, _ = eval_map(gt_all, pr_all, 0.5)
    m5095 = float(
        np.mean([eval_map(gt_all, pr_all, threshold)[0] for threshold in np.arange(0.5, 1.0, 0.05)])
    )
    ce_mean, ce_std, n_ce = center_error(gt_all, pr_all)
    return {
        "mAP50": round(float(m50), 4),
        "mAP50_95": round(float(m5095), 4),
        "center_err_px": {
            "mean": round(ce_mean, 3) if ce_mean is not None else None,
            "std": round(ce_std, 3) if ce_std is not None else None,
            "n": int(n_ce),
        },
        "n_gt": int(sum(len(gt) for gt in gt_all.values())),
        "n_pred": int(sum(len(pred) for pred in pr_all.values())),
    }


def prepare_bootstrap_components(gt_all, pr_all, meta_all, threshold=0.5):
    """按场景预计算每类 conf/tp/fp，供场景级 bootstrap 重采样。"""
    scene_to_sids: dict[str, list[str]] = {}
    for sid in gt_all:
        scene_to_sids.setdefault(meta_all[sid]["group_id"], []).append(sid)

    per_scene: dict[str, dict[int, dict]] = {}
    for scene_id, sids in scene_to_sids.items():
        class_data: dict[int, dict] = {}
        for sid in sids:
            gt = gt_all[sid]
            pred = pr_all[sid]
            classes = set(int(c) for c in gt[:, 0]) if len(gt) else set()
            if len(pred):
                classes |= set(int(c) for c in pred[:, 0])
            for cls in classes:
                entry = class_data.setdefault(cls, {"conf": [], "tp": [], "fp": [], "n_gt": 0})
                gt_cls = gt[gt[:, 0] == cls]
                pred_cls = pred[pred[:, 0] == cls]
                entry["n_gt"] += len(gt_cls)
                if not len(pred_cls):
                    continue
                order = np.argsort(-pred_cls[:, 1])
                pred_cls = pred_cls[order]
                matched = np.zeros(len(gt_cls), dtype=bool)
                tp = np.zeros(len(pred_cls), dtype=np.int8)
                fp = np.zeros(len(pred_cls), dtype=np.int8)
                ious = iou_matrix(pred_cls[:, 2:], gt_cls[:, 1:]) if len(gt_cls) else np.zeros((len(pred_cls), 0))
                for idx in range(len(pred_cls)):
                    candidates = np.where(~matched)[0]
                    if len(candidates):
                        best = candidates[np.argmax(ious[idx, candidates])]
                        if ious[idx, best] >= threshold:
                            tp[idx] = 1
                            matched[best] = True
                    if not tp[idx]:
                        fp[idx] = 1
                entry["conf"].append(pred_cls[:, 1])
                entry["tp"].append(tp)
                entry["fp"].append(fp)
        for cls, entry in class_data.items():
            entry["conf"] = np.concatenate(entry["conf"]) if entry["conf"] else np.zeros(0)
            entry["tp"] = np.concatenate(entry["tp"]) if entry["tp"] else np.zeros(0, dtype=np.int8)
            entry["fp"] = np.concatenate(entry["fp"]) if entry["fp"] else np.zeros(0, dtype=np.int8)
        per_scene[scene_id] = class_data
    return per_scene


def bootstrap_map50(per_scene, n_boot=200, seed=20261225):
    scene_ids = sorted(per_scene)
    rng = random.Random(seed)
    values = []
    for _ in range(n_boot):
        sampled = [rng.choice(scene_ids) for _ in scene_ids]
        classes = sorted({cls for scene in sampled for cls in per_scene[scene]})
        aps = []
        for cls in classes:
            confs, tps, fps = [], [], []
            n_gt = 0
            for scene in sampled:
                entry = per_scene[scene].get(cls)
                if not entry:
                    continue
                confs.append(entry["conf"])
                tps.append(entry["tp"])
                fps.append(entry["fp"])
                n_gt += entry["n_gt"]
            if n_gt == 0:
                continue
            conf = np.concatenate(confs)
            tp = np.concatenate(tps)
            fp = np.concatenate(fps)
            order = np.argsort(-conf)
            ap = ap_101(tp[order], fp[order], n_gt)
            if ap is not None:
                aps.append(ap)
        values.append(float(np.mean(aps)))
    values = np.array(values)
    return {
        "n_boot": n_boot,
        "mean": float(values.mean()),
        "ci_low": float(np.percentile(values, 2.5)),
        "ci_high": float(np.percentile(values, 97.5)),
        "std": float(values.std(ddof=1)),
    }


def match_predictions(gt: np.ndarray, pred: np.ndarray, conf: float, iou_thr=0.5):
    """返回按置信度贪心匹配后的 tp/fp 标签及位置匹配结果。"""
    selected = pred[pred[:, 1] >= conf] if len(pred) else pred
    if not len(selected):
        return selected, np.zeros(0, dtype=np.int8), []
    order = np.argsort(-selected[:, 1])
    selected = selected[order]
    matched = np.zeros(len(gt), dtype=bool)
    tp = np.zeros(len(selected), dtype=np.int8)
    location_pairs = []
    ious = iou_matrix(selected[:, 2:], gt[:, 1:]) if len(gt) else np.zeros((len(selected), 0))
    for idx, box in enumerate(selected):
        same = np.where((gt[:, 0] == box[0]) & ~matched)[0]
        best_same = same[np.argmax(ious[idx, same])] if len(same) else None
        if best_same is not None and ious[idx, best_same] >= iou_thr:
            tp[idx] = 1
            matched[best_same] = True
            continue
        if len(gt):
            best_any = int(np.argmax(ious[idx]))
            if ious[idx, best_any] >= iou_thr:
                location_pairs.append((int(gt[best_any, 0]), int(box[0]), float(box[1])))
    fp = (tp == 0).astype(np.int8)
    return selected, tp, location_pairs, fp


def threshold_and_calibration(gt_all, pr_all):
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    rows = []
    all_conf, all_correct = [], []
    for conf in thresholds:
        tp_total = fp_total = fn_total = 0
        for sid, gt in gt_all.items():
            pred = pr_all[sid]
            if not len(pred):
                fn_total += len(gt)
                continue
            selected = pred[pred[:, 1] >= conf]
            order = np.argsort(-selected[:, 1]) if len(selected) else np.array([], dtype=int)
            selected = selected[order]
            matched = np.zeros(len(gt), dtype=bool)
            ious = iou_matrix(selected[:, 2:], gt[:, 1:]) if len(selected) and len(gt) else np.zeros((len(selected), len(gt)))
            tp = 0
            for idx, box in enumerate(selected):
                same = np.where((gt[:, 0] == box[0]) & ~matched)[0]
                if len(same):
                    best = same[np.argmax(ious[idx, same])]
                    if ious[idx, best] >= 0.5:
                        matched[best] = True
                        tp += 1
            tp_total += tp
            fp_total += len(selected) - tp
            fn_total += int((~matched).sum())
        precision = tp_total / max(tp_total + fp_total, 1)
        recall = tp_total / max(tp_total + fn_total, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        rows.append(
            {
                "threshold": conf,
                "tp": int(tp_total),
                "fp": int(fp_total),
                "fn": int(fn_total),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
            }
        )
    # 校准统计使用全部预测（conf >= 0.1），以 IoU 0.5 与同类贪心匹配判定正确性。
    for sid, gt in gt_all.items():
        pred = pr_all[sid]
        if not len(pred):
            continue
        selected = pred[pred[:, 1] >= 0.1]
        selected = selected[np.argsort(-selected[:, 1])]
        matched = np.zeros(len(gt), dtype=bool)
        ious = iou_matrix(selected[:, 2:], gt[:, 1:]) if len(selected) and len(gt) else np.zeros((len(selected), len(gt)))
        for idx, box in enumerate(selected):
            same = np.where((gt[:, 0] == box[0]) & ~matched)[0]
            correct = 0
            if len(same):
                best = same[np.argmax(ious[idx, same])]
                if ious[idx, best] >= 0.5:
                    matched[best] = True
                    correct = 1
            all_conf.append(float(box[1]))
            all_correct.append(correct)
    conf_arr = np.array(all_conf, dtype=np.float64)
    correct_arr = np.array(all_correct, dtype=np.float64)
    bins = np.linspace(0.1, 1.0, 10)
    reliability = []
    ece = 0.0
    for left, right in zip(bins[:-1], bins[1:]):
        mask = (conf_arr >= left) & (conf_arr < right if right < 1.0 else conf_arr <= right)
        if mask.sum() == 0:
            continue
        avg_conf = float(conf_arr[mask].mean())
        accuracy = float(correct_arr[mask].mean())
        count = int(mask.sum())
        reliability.append(
            {"left": float(left), "right": float(right), "count": count, "avg_conf": avg_conf, "accuracy": accuracy}
        )
        ece += count / len(conf_arr) * abs(accuracy - avg_conf)
    brier = float(np.mean((conf_arr - correct_arr) ** 2)) if len(conf_arr) else None
    return {
        "thresholds": rows,
        "reliability": reliability,
        "ece": float(ece),
        "brier": brier,
        "n_predictions": int(len(conf_arr)),
    }


def confusion_pairs(gt_all, pr_all, class_names):
    counts: dict[tuple[int, int], int] = {}
    for sid, gt in gt_all.items():
        pred = pr_all[sid]
        if not len(pred) or not len(gt):
            continue
        order = np.argsort(-pred[:, 1])
        pred = pred[order]
        matched = np.zeros(len(gt), dtype=bool)
        ious = iou_matrix(pred[:, 2:], gt[:, 1:])
        for idx, box in enumerate(pred):
            same = np.where((gt[:, 0] == box[0]) & ~matched)[0]
            if len(same):
                best = same[np.argmax(ious[idx, same])]
                if ious[idx, best] >= 0.5:
                    matched[best] = True
                    continue
            best_any = int(np.argmax(ious[idx]))
            if ious[idx, best_any] >= 0.5:
                key = (int(gt[best_any, 0]), int(box[0]))
                if key[0] != key[1]:
                    counts[key] = counts.get(key, 0) + 1
    ordered = sorted(counts.items(), key=lambda item: -item[1])
    return [
        {
            "gt": class_names[gt_id],
            "pred": class_names[pred_id],
            "count": count,
        }
        for (gt_id, pred_id), count in ordered[:20]
    ]


def per_class_ap50(gt_all, pr_all, class_names):
    aps = []
    for cls, name in enumerate(class_names):
        n_gt = sum(int((gt[:, 0] == cls).sum()) for gt in gt_all.values())
        if n_gt == 0:
            continue
        confs, tps, fps = [], [], []
        for sid, gt in gt_all.items():
            pred = pr_all[sid]
            pred_cls = pred[pred[:, 0] == cls] if len(pred) else pred
            gt_cls = gt[gt[:, 0] == cls]
            if not len(pred_cls):
                continue
            order = np.argsort(-pred_cls[:, 1])
            pred_cls = pred_cls[order]
            matched = np.zeros(len(gt_cls), dtype=bool)
            ious = iou_matrix(pred_cls[:, 2:], gt_cls[:, 1:]) if len(gt_cls) else np.zeros((len(pred_cls), 0))
            tp = np.zeros(len(pred_cls), dtype=np.int8)
            for idx in range(len(pred_cls)):
                candidates = np.where(~matched)[0]
                if len(candidates):
                    best = candidates[np.argmax(ious[idx, candidates])]
                    if ious[idx, best] >= 0.5:
                        tp[idx] = 1
                        matched[best] = True
            confs.append(pred_cls[:, 1])
            tps.append(tp)
            fps.append(1 - tp)
        conf = np.concatenate(confs)
        tp = np.concatenate(tps)
        fp = np.concatenate(fps)
        order = np.argsort(-conf)
        ap = ap_101(tp[order], fp[order], n_gt)
        aps.append({"class": name, "ap50": float(ap), "n_gt": int(n_gt)})
    return sorted(aps, key=lambda row: row["ap50"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--controlled-root", required=True)
    parser.add_argument("--original-runs", required=True)
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--bootstrap", type=int, default=200)
    args = parser.parse_args()

    source_root = Path(args.source_root)
    controlled_root = Path(args.controlled_root)
    original_runs = Path(args.original_runs)
    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    class_names = json.loads((source_root / "classes.json").read_text(encoding="utf-8"))["classes"]
    records = []
    detailed = {}
    for run in ("B", "C", "D"):
        run_dir = {"B": "B_occ", "C": "C_1024", "D": "D_finetune"}[run]
        for condition in CONDITIONS:
            if condition == "clean":
                root, split = source_root, "test"
                pred_path = original_runs / run_dir / "pred_test.json"
            else:
                root, split = controlled_root, condition
                pred_path = pred_dir / f"{run}_{condition}.json"
            gt_all, pr_all, info_all, meta_all = load_predictions(root, split, pred_path)
            summary = summarize(gt_all, pr_all, info_all, meta_all)
            summary.update({"run": run, "condition": condition})
            if condition in ("clean", "all"):
                components = prepare_bootstrap_components(gt_all, pr_all, meta_all, threshold=0.5)
                summary["mAP50_ci95"] = bootstrap_map50(
                    components, n_boot=args.bootstrap, seed=20261225
                )
            records.append(summary)
            print(json.dumps(summary, ensure_ascii=False))

            if (run, condition) in (("C", "clean"), ("D", "clean"), ("D", "all")):
                detailed[f"{run}_{condition}"] = {
                    "thresholds": threshold_and_calibration(gt_all, pr_all),
                    "top_confusions": confusion_pairs(gt_all, pr_all, class_names),
                    "worst_classes": per_class_ap50(gt_all, pr_all, class_names)[:20],
                }

    (out_dir / "controlled_metrics.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out_dir / "controlled_metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "run",
                "condition",
                "mAP50",
                "mAP50_95",
                "center_err_mean",
                "center_err_std",
                "n_gt",
                "n_pred",
                "ci_low",
                "ci_high",
            ]
        )
        for row in records:
            ci = row.get("mAP50_ci95", {})
            writer.writerow(
                [
                    row["run"],
                    row["condition"],
                    row["mAP50"],
                    row["mAP50_95"],
                    row["center_err_px"]["mean"],
                    row["center_err_px"]["std"],
                    row["n_gt"],
                    row["n_pred"],
                    ci.get("ci_low"),
                    ci.get("ci_high"),
                ]
            )
    (out_dir / "detailed_analysis.json").write_text(
        json.dumps(detailed, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
