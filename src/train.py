"""训练入口：读取配置，生成 data.yaml，调用 Ultralytics 训练并保存运行记录。

用法:
  python src/train.py --config configs/baseline.yaml --run A_baseline --data data/synth_noocc --imgsz 512
  python src/train.py --config configs/baseline.yaml --run D_finetune --data data/synth_degraded \
      --weights runs/C_1024/weights/best.pt --freeze 10 --epochs 15 --lr0 0.0005
"""
import argparse
import json
import os
import time

import yaml
from ultralytics import YOLO


def write_data_yaml(data_root, classes_path, val_root, train_sub="train"):
    classes = json.load(open(classes_path, encoding="utf-8"))["classes"]
    content = {
        "path": os.path.abspath(data_root),
        "train": f"images/{train_sub}",
        "val": os.path.abspath(os.path.join(val_root, "images", "val")),
        "names": {i: c for i, c in enumerate(classes)},
    }
    p = os.path.join(data_root, "data.yaml")
    yaml.safe_dump(content, open(p, "w", encoding="utf-8"), allow_unicode=True, sort_keys=False)
    return p, len(classes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--run", required=True, help="运行编号，如 A_baseline")
    ap.add_argument("--data", default="data/synth", help="训练集根目录（含 images/train）")
    ap.add_argument("--val", default="data/synth", help="验证集根目录")
    ap.add_argument("--model", default=None, help="预训练模型名，默认取配置 train.model")
    ap.add_argument("--weights", default=None, help="从已有检查点继续/微调")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr0", type=float, default=None)
    ap.add_argument("--train-subdir", default="train", help="训练图像子目录名，微调时为 ft")
    ap.add_argument("--freeze", type=int, default=0, help="冻结前 N 层（微调时冻结骨干）")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    t = cfg["train"]
    run_dir = os.path.join("runs", args.run)
    os.makedirs(run_dir, exist_ok=True)
    data_yaml, n_cls = write_data_yaml(args.data, os.path.join(args.data, "classes.json"), args.val, args.train_subdir)
    params = {
        "data": data_yaml, "imgsz": args.imgsz or t["imgsz"], "batch": args.batch or t["batch"],
        "epochs": args.epochs or t["epochs"], "optimizer": t["optimizer"], "lr0": args.lr0 or t["lr0"],
        "weight_decay": t["weight_decay"], "patience": t["patience"], "seed": t["seed"],
        "mosaic": t["mosaic"], "workers": t["workers"], "pretrained": t["pretrained"],
        "project": os.path.abspath("runs"), "name": args.run, "exist_ok": True, "verbose": False, "plots": True,
        # 任务相关增强：不做翻转（地图左右阵营固定），平移/缩放限制在 ±5%
        "fliplr": 0.0, "flipud": 0.0, "translate": 0.05, "scale": 0.05, "degrees": 0.0,
        "shear": 0.0, "perspective": 0.0, "mixup": 0.0, "copy_paste": 0.0,
        "hsv_h": 0.015, "hsv_s": 0.4, "hsv_v": 0.4, "erasing": 0.0,
        "freeze": args.freeze or None, "deterministic": True,
    }
    model = YOLO(args.weights or args.model or t["model"])
    json.dump({"run": args.run, "params": {k: str(v) for k, v in params.items()}, "n_classes": n_cls,
               "weights_init": args.weights, "started": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(os.path.join(run_dir, "run_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    model.train(**params)
    print("done", args.run)


if __name__ == "__main__":
    main()
