"""推理入口：对指定子集逐帧推理，输出统一格式的预测结果与单帧延迟。

后处理与 Ultralytics 验证器保持一致（conf=0.001、NMS IoU=0.7、max_det=100、multi_label=True，
即一个框可保留多个超过阈值的类别），以保证 mAP 口径与训练日志中的验证指标可比。
输入图像为 cv2 读到的 BGR 数组（Ultralytics 对 numpy 输入按 BGR 解释）。

输出 json: {"run":..., "imgsz":..., "slices":..., "latency_ms": {...}, "preds": {sample_id: [[cls, conf, x1, y1, x2, y2], ...]}}

用法:
  python src/predict.py --weights runs/A_baseline/weights/best.pt --split test --root data/synth --out runs/A_baseline/pred_test.json --imgsz 512
  python src/predict.py --weights runs/D/weights/best.pt --split test --root data/synth --out ... --imgsz 1024 --slices 2
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils import nms as unms
from ultralytics.utils import ops


def nms_xyxy(boxes, scores, iou_thr):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        b = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        iou = inter / (a + b - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


class Infer:
    """封装 Ultralytics 预处理-推理-NMS 流程，使后处理与验证器一致。"""

    def __init__(self, weights, imgsz, conf, iou=0.7, max_det=100, device=None):
        self.model = YOLO(weights)
        if device:
            self.model.to(device)
        self.imgsz, self.conf, self.iou, self.max_det = imgsz, conf, iou, max_det
        # 一次空跑以构建 predictor（letterbox/设备/精度等状态）
        self.model.predict(np.zeros((64, 64, 3), np.uint8), imgsz=imgsz, conf=conf, iou=iou, max_det=max_det, verbose=False)
        self.p = self.model.predictor
        self.device = next(self.model.model.parameters()).device
        self.nc = len(self.model.names)

    def __call__(self, im):
        """im: BGR uint8 (H,W,3)。返回 (N,6) [cls, conf, x1, y1, x2, y2] 与耗时 ms。"""
        t0 = time.perf_counter()
        imt = self.p.preprocess(self.p.pre_transform([im]))
        preds = self.p.inference(imt)
        # RT-DETR 等端到端模型：推理输出为 [一对一遍历结果 (1,300,6) xywh+conf+cls, 原始中间量]，
        # 只需按置信度与 max_det 过滤，且框为归一化 xywh，需转成 xyxy 后再映射回原图
        self.end2end = isinstance(preds, (list, tuple)) and isinstance(preds[0], torch.Tensor) and preds[0].shape[-1] == 6
        out = unms.non_max_suppression(
            preds, self.conf, self.iou, classes=None,
            nc=0 if self.p.args.task == "detect" else self.nc,
            multi_label=not self.end2end, agnostic=False, max_det=self.max_det,
            end2end=self.end2end,
        )
        x = out[0][0] if isinstance(out, tuple) else out[0]
        if x is None or len(x) == 0:
            arr = np.zeros((0, 6), dtype=np.float32)
        else:
            x = x.detach().clone()
            if self.end2end:  # 端到端输出为归一化 xywh（相对网络输入尺寸），先转 xyxy 再还原到输入像素尺度
                x[:, :4] = ops.xywh2xyxy(x[:, :4])
                x[:, [0, 2]] *= imt.shape[3]
                x[:, [1, 3]] *= imt.shape[2]
            x[:, :4] = ops.scale_boxes(imt.shape[2:], x[:, :4], im.shape[:2])
            arr = torch.cat([x[:, 5:6], x[:, 4:5], x[:, :4]], 1).float().cpu().numpy()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return arr, (time.perf_counter() - t0) * 1000


def to_array(res):
    r = res[0].boxes
    if len(r) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    return np.concatenate([r.cls[:, None].float().cpu().numpy(), r.conf[:, None].float().cpu().numpy(),
                           r.xyxy.float().cpu().numpy()], axis=1)


def predict_full(infer, im, imgsz, conf):
    return infer(im)


def predict_sliced(infer, im, imgsz, conf, n=2, overlap=0.4):
    """n×n 重叠切片推理：每个切片放大到 imgsz 后检测，坐标映射回全图再做 NMS 合并。"""
    t0 = time.perf_counter()
    H, W = im.shape[:2]
    tile = int(H * (1 + (n - 1) * overlap) / n)
    stride = int((H - tile) / (n - 1)) if n > 1 else 0
    out = []
    for i in range(n):
        for j in range(n):
            x0, y0 = j * stride, i * stride
            crop = im[y0:y0 + tile, x0:x0 + tile]
            a, _ = infer(crop)
            if len(a):
                a[:, 2] += x0
                a[:, 3] += y0
                a[:, 4] += x0
                a[:, 5] += y0
                out.append(a)
    if getattr(infer, "device", torch.device("cpu")).type == "cuda":
        torch.cuda.synchronize()
    lat = (time.perf_counter() - t0) * 1000
    if not out:
        return np.zeros((0, 6), dtype=np.float32), lat
    a = np.concatenate(out)
    # 先按类别 NMS，再做跨类别 NMS 去除同一位置的重复框
    keep_all = []
    for c in np.unique(a[:, 0]):
        idx = np.where(a[:, 0] == c)[0]
        keep_all.extend(idx[nms_xyxy(a[idx, 2:], a[idx, 1], 0.5)])
    a = a[np.array(keep_all)]
    keep = nms_xyxy(a[:, 2:], a[:, 1], 0.6)
    return a[keep], lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--root", default="data/synth")
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--slices", type=int, default=1, help="切片数 n（n×n），1 表示整帧推理")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    infer = Infer(args.weights, args.imgsz, args.conf, device=args.device)
    img_dir = os.path.join(args.root, "images", args.split)
    names = sorted(f for f in os.listdir(img_dir) if f.endswith(".png"))
    preds, lat = {}, []
    for k, nm in enumerate(names):
        # Ultralytics 对 numpy 输入按 BGR 解释，直接传入 cv2 读到的 BGR 图像（不要转 RGB，否则通道错位）
        im = cv2.imread(os.path.join(img_dir, nm))
        if args.slices > 1:
            a, ms = predict_sliced(infer, im, args.imgsz, args.conf, args.slices)
        else:
            a, ms = predict_full(infer, im, args.imgsz, args.conf)
        if k >= args.warmup:
            lat.append(ms)
        preds[nm[:-4]] = a.round(4).tolist()
    device_label = (
        torch.cuda.get_device_name(infer.device)
        if infer.device.type == "cuda"
        else str(infer.device)
    )
    lat_ms = {"median": float(np.median(lat)), "mean": float(np.mean(lat)), "p95": float(np.percentile(lat, 95)),
              "n": len(lat), "device": device_label}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"weights": args.weights, "split": args.split, "root": args.root, "imgsz": args.imgsz,
               "slices": args.slices, "conf": args.conf, "latency_ms": lat_ms, "preds": preds},
              open(args.out, "w", encoding="utf-8"))
    print("saved", args.out, "latency", lat_ms)


if __name__ == "__main__":
    main()
