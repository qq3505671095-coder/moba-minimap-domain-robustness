"""基于现有检测结果评估匈牙利轨迹关联与 EMA 中心平滑。

评测流程:
  1. 在置信度阈值下过滤预测，并做跨类别 NMS，消除 multi-label 重复框。
  2. 按场景读取连续帧，在同类别、空间门限内用匈牙利算法关联相邻帧检测。
  3. 对每条轨迹维护中心点指数滑动平均（EMA）。
  4. 将检测与真值按类别和 IoU 匹配，统计中心误差、ID 切换、碎片化与长轨迹覆盖率。

用法:
  python src/trajectory_eval.py \
      --source-root ../moba-minimap/data/synth \
      --controlled-root ../controlled_data \
      --original-runs ../moba-minimap/runs \
      --pred-dir ../experiments/preds \
      --out ../experiments/tracking
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import iou_matrix  # noqa: E402

CONDITIONS = ("clean", "color", "scale", "blur", "jpeg", "all")
ALPHAS = (1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2)


@dataclass
class Track:
    track_id: int
    cls: int
    last_frame: int
    last_center: np.ndarray
    ema_center: np.ndarray


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        index = int(order[0])
        keep.append(index)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[index, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[index, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[index, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[index, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area_a = (boxes[index, 2] - boxes[index, 0]) * (boxes[index, 3] - boxes[index, 1])
        area_b = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_a + area_b - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def clean_predictions(raw: list[list[float]], conf: float, nms_iou: float = 0.5) -> np.ndarray:
    pred = np.asarray(raw, dtype=np.float64).reshape(-1, 6)
    if not len(pred):
        return pred
    pred = pred[pred[:, 1] >= conf]
    if not len(pred):
        return pred
    keep = nms_xyxy(pred[:, 2:], pred[:, 1], nms_iou)
    return pred[np.asarray(keep, dtype=int)]


def load_gt_for_frame(root: Path, split: str, sid: str):
    meta = json.loads((root / "meta" / split / f"{sid}.json").read_text(encoding="utf-8"))
    gt = []
    for hero in meta["heroes"]:
        if int(hero["occ_level"]) == 3:
            continue
        x, y, w, h = float(hero["x"]), float(hero["y"]), float(hero["w"]), float(hero["h"])
        gt.append(
            {
                "hero_id": str(hero["name"]),
                "cls": int(hero["cls"]),
                "box": np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2], dtype=np.float64),
                "center": np.array([x, y], dtype=np.float64),
            }
        )
    return meta, gt


def match_detections_to_gt(pred: np.ndarray, gt: list[dict], iou_thr: float = 0.5):
    assignment: list[str | None] = [None] * len(pred)
    if not len(pred) or not gt:
        return assignment
    gt_boxes = np.stack([item["box"] for item in gt])
    gt_cls = np.array([item["cls"] for item in gt], dtype=int)
    matched = np.zeros(len(gt), dtype=bool)
    ious = iou_matrix(pred[:, 2:], gt_boxes)
    for det_index in np.argsort(-pred[:, 1]):
        cls = int(pred[det_index, 0])
        candidates = np.where((gt_cls == cls) & ~matched)[0]
        if not len(candidates):
            continue
        best = int(candidates[np.argmax(ious[det_index, candidates])])
        if ious[det_index, best] >= iou_thr:
            assignment[int(det_index)] = gt[best]["hero_id"]
            matched[best] = True
    return assignment


def associate_scene(
    frames: list[tuple[str, np.ndarray, list[dict]]],
    conf: float,
    max_gap: int = 2,
    base_gate: float = 28.0,
    ema_alpha: float = 0.5,
):
    tracks: dict[int, Track] = {}
    next_track_id = 1
    frame_records = []

    for frame_index, (sid, pred, gt) in enumerate(frames):
        detections = clean_predictions(pred.tolist(), conf=conf)
        gt_assignment = match_detections_to_gt(detections, gt)
        det_centers = np.stack(
            [(detections[:, 2] + detections[:, 4]) / 2, (detections[:, 3] + detections[:, 5]) / 2],
            axis=1,
        ) if len(detections) else np.zeros((0, 2))

        active_ids = [
            track_id
            for track_id, track in tracks.items()
            if 0 < frame_index - track.last_frame <= max_gap
        ]
        matched_track_by_det = {}
        if active_ids and len(detections):
            cost = np.full((len(active_ids), len(detections)), 1e9, dtype=np.float64)
            for row, track_id in enumerate(active_ids):
                track = tracks[track_id]
                gate = base_gate * (frame_index - track.last_frame)
                for col in range(len(detections)):
                    if int(detections[col, 0]) != track.cls:
                        continue
                    distance = float(np.linalg.norm(det_centers[col] - track.last_center))
                    if distance <= gate:
                        cost[row, col] = distance
            rows, cols = linear_sum_assignment(cost)
            for row, col in zip(rows, cols):
                if cost[row, col] < 1e8:
                    matched_track_by_det[int(col)] = active_ids[int(row)]

        det_track_ids = []
        for det_index in range(len(detections)):
            track_id = matched_track_by_det.get(det_index)
            center = det_centers[det_index]
            if track_id is None:
                track_id = next_track_id
                next_track_id += 1
                tracks[track_id] = Track(
                    track_id=track_id,
                    cls=int(detections[det_index, 0]),
                    last_frame=frame_index,
                    last_center=center.copy(),
                    ema_center=center.copy(),
                )
            else:
                track = tracks[track_id]
                if track.last_frame == frame_index - 1:
                    track.ema_center = ema_alpha * center + (1.0 - ema_alpha) * track.ema_center
                else:
                    track.ema_center = center.copy()
                track.last_frame = frame_index
                track.last_center = center.copy()
            det_track_ids.append(track_id)

        stale = [
            track_id
            for track_id, track in tracks.items()
            if frame_index - track.last_frame > max_gap
        ]
        for track_id in stale:
            del tracks[track_id]

        for det_index, (cls, score, x1, y1, x2, y2) in enumerate(detections):
            frame_records.append(
                {
                    "frame": frame_index,
                    "sid": sid,
                    "track_id": int(det_track_ids[det_index]),
                    "cls": int(cls),
                    "conf": float(score),
                    "center": det_centers[det_index].copy(),
                    "gt_hero": gt_assignment[det_index],
                    "is_tp": gt_assignment[det_index] is not None,
                }
            )
    return frame_records


def evaluate_condition(
    root: Path,
    split: str,
    pred_path: Path,
    conf: float,
    iou_thr: float = 0.5,
    ema_alpha: float = 0.5,
    max_gap: int = 2,
    base_gate: float = 28.0,
):
    payload = json.loads(pred_path.read_text(encoding="utf-8"))
    preds = payload["preds"]
    scene_to_sids: dict[str, list[str]] = {}
    for sid in sorted(preds):
        meta = json.loads((root / "meta" / split / f"{sid}.json").read_text(encoding="utf-8"))
        scene_to_sids.setdefault(meta["group_id"], []).append(sid)

    all_errors_raw = []
    all_errors_ema: dict[float, list[float]] = {alpha: [] for alpha in ALPHAS}
    id_switches = 0
    fragmentation = 0
    gt_matched_total = 0
    dominant_hits = 0
    track_lengths: list[int] = []
    track_purity_hits = 0
    track_purity_total = 0
    detections_total = 0
    matched_total = 0

    for scene_id, sids in sorted(scene_to_sids.items()):
        frames = []
        gt_centers_by_sid: dict[tuple[str, str], np.ndarray] = {}
        for sid in sorted(sids):
            meta, gt = load_gt_for_frame(root, split, sid)
            frames.append((sid, np.asarray(preds[sid], dtype=np.float64).reshape(-1, 6), gt))
            for item in gt:
                gt_centers_by_sid[(sid, str(item["hero_id"]))] = item["center"]

        records = associate_scene(
            frames,
            conf=conf,
            max_gap=max_gap,
            base_gate=base_gate,
            ema_alpha=ema_alpha,
        )
        detections_total += len(records)
        matched = [item for item in records if item["is_tp"]]
        matched_total += len(matched)

        by_track: dict[int, list[dict]] = {}
        for item in records:
            by_track.setdefault(item["track_id"], []).append(item)
        for track_items in by_track.values():
            track_lengths.append(len(track_items))
            gt_ids = [item["gt_hero"] for item in track_items if item["gt_hero"] is not None]
            track_purity_total += len(track_items)
            if gt_ids:
                values, counts = np.unique(gt_ids, return_counts=True)
                track_purity_hits += int(counts.max())

        for track_id, track_items in by_track.items():
            track_items = sorted(track_items, key=lambda item: item["frame"])
            ema_by_alpha = {alpha: None for alpha in ALPHAS}
            last_frame = None
            for item in track_items:
                raw_center = item["center"]
                for alpha in ALPHAS:
                    if ema_by_alpha[alpha] is None or last_frame is None or item["frame"] != last_frame + 1:
                        ema_by_alpha[alpha] = raw_center.copy()
                    else:
                        ema_by_alpha[alpha] = alpha * raw_center + (1.0 - alpha) * ema_by_alpha[alpha]
                if item["is_tp"]:
                    gt_center = gt_centers_by_sid[(item["sid"], item["gt_hero"])]
                    all_errors_raw.append(float(np.linalg.norm(raw_center - gt_center)))
                    for alpha in ALPHAS:
                        all_errors_ema[alpha].append(float(np.linalg.norm(ema_by_alpha[alpha] - gt_center)))
                last_frame = item["frame"]

        per_gt: dict[str, list[dict]] = {}
        for item in matched:
            per_gt.setdefault(item["gt_hero"], []).append(item)
        for hero_items in per_gt.values():
            hero_items = sorted(hero_items, key=lambda item: item["frame"])
            gt_matched_total += len(hero_items)
            track_ids = [item["track_id"] for item in hero_items]
            id_switches += sum(
                1 for left, right in zip(track_ids[:-1], track_ids[1:]) if left != right
            )
            values, counts = np.unique(track_ids, return_counts=True)
            fragmentation += max(len(values) - 1, 0)
            dominant_hits += int(counts.max())

    track_lengths_arr = np.asarray(track_lengths, dtype=np.float64) if track_lengths else np.zeros(0)
    long_track_coverage = (
        float(track_lengths_arr[track_lengths_arr >= 5].sum() / track_lengths_arr.sum())
        if len(track_lengths_arr) and track_lengths_arr.sum() > 0
        else 0.0
    )
    raw_arr = np.asarray(all_errors_raw, dtype=np.float64)
    ema_metrics = {}
    for alpha in ALPHAS:
        arr = np.asarray(all_errors_ema[alpha], dtype=np.float64)
        ema_metrics[str(alpha)] = {
            "mean": float(arr.mean()) if len(arr) else None,
            "median": float(np.median(arr)) if len(arr) else None,
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "p95": float(np.percentile(arr, 95)) if len(arr) else None,
            "n": int(len(arr)),
        }
    return {
        "frames": len(preds),
        "scenes": len(scene_to_sids),
        "conf_threshold": conf,
        "nms_iou": 0.5,
        "max_gap": max_gap,
        "base_gate_px": base_gate,
        "detections": int(detections_total),
        "matched_detections": int(matched_total),
        "detection_match_rate": float(matched_total / max(detections_total, 1)),
        "gt_matched_detections": int(gt_matched_total),
        "id_switches": int(id_switches),
        "fragmentation": int(fragmentation),
        "id_switches_per_100_matched": float(
            100.0 * id_switches / max(gt_matched_total, 1)
        ),
        "fragmentation_per_100_matched": float(
            100.0 * fragmentation / max(gt_matched_total, 1)
        ),
        "dominant_track_consistency": float(dominant_hits / max(gt_matched_total, 1)),
        "track_purity": float(track_purity_hits / max(track_purity_total, 1)),
        "long_track_coverage": long_track_coverage,
        "tracks": int(len(track_lengths)),
        "median_track_length": float(np.median(track_lengths)) if track_lengths else 0.0,
        "raw_center_error": {
            "mean": float(raw_arr.mean()) if len(raw_arr) else None,
            "median": float(np.median(raw_arr)) if len(raw_arr) else None,
            "std": float(raw_arr.std(ddof=1)) if len(raw_arr) > 1 else 0.0,
            "p95": float(np.percentile(raw_arr, 95)) if len(raw_arr) else None,
            "n": int(len(raw_arr)),
        },
        "ema_center_error": ema_metrics,
        "ema_alpha_default": ema_alpha,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--controlled-root", required=True)
    parser.add_argument("--original-runs", required=True)
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--max-gap", type=int, default=2)
    parser.add_argument("--base-gate", type=float, default=28.0)
    args = parser.parse_args()

    source_root = Path(args.source_root)
    controlled_root = Path(args.controlled_root)
    original_runs = Path(args.original_runs)
    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    run_dir_map = {"B": "B_occ", "C": "C_1024", "D": "D_finetune"}
    for run in ("B", "C", "D"):
        for condition in CONDITIONS:
            if condition == "clean":
                root, split = source_root, "test"
                pred_path = original_runs / run_dir_map[run] / "pred_test.json"
            else:
                root, split = controlled_root, condition
                pred_path = pred_dir / f"{run}_{condition}.json"
            result = evaluate_condition(
                root,
                split,
                pred_path,
                conf=args.conf,
                max_gap=args.max_gap,
                base_gate=args.base_gate,
            )
            result.update({"run": run, "condition": condition})
            records.append(result)
            print(json.dumps(result, ensure_ascii=False))

    (out_dir / "tracking_metrics.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fields = [
        "run",
        "condition",
        "frames",
        "scenes",
        "detections",
        "matched_detections",
        "detection_match_rate",
        "id_switches",
        "fragmentation",
        "id_switches_per_100_matched",
        "fragmentation_per_100_matched",
        "dominant_track_consistency",
        "track_purity",
        "long_track_coverage",
        "raw_center_mean",
        "ema05_center_mean",
    ]
    with (out_dir / "tracking_metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for item in records:
            writer.writerow(
                [
                    item["run"],
                    item["condition"],
                    item["frames"],
                    item["scenes"],
                    item["detections"],
                    item["matched_detections"],
                    round(item["detection_match_rate"], 4),
                    item["id_switches"],
                    item["fragmentation"],
                    round(item["id_switches_per_100_matched"], 4),
                    round(item["fragmentation_per_100_matched"], 4),
                    round(item["dominant_track_consistency"], 4),
                    round(item["track_purity"], 4),
                    round(item["long_track_coverage"], 4),
                    round(item["raw_center_error"]["mean"], 4),
                    round(item["ema_center_error"]["0.5"]["mean"], 4),
                ]
            )


if __name__ == "__main__":
    main()
