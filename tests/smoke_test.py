"""Self-contained smoke test for the non-training parts of the project.

It builds tiny fake DataDragon assets, runs the real generator, prepares a
scene-disjoint manifest, creates controlled degradations, writes synthetic
prediction files, and then runs the metric, tracking, visualization and
figure-generation scripts on that fixture.  No downloaded assets, checkpoints
or full dataset are required.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PYTHON = sys.executable


def run(args: list[str], cwd: Path | None = None) -> None:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        args,
        cwd=str(cwd or ROOT),
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(args)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    print("OK", Path(args[1]).name if len(args) > 1 else args[0])


def make_assets(raw: Path) -> None:
    (raw / "champion").mkdir(parents=True)
    (raw / "map").mkdir(parents=True)
    names = [
        "Aatrox", "Ahri", "Akali", "Alistar", "Amumu",
        "Annie", "Ashe", "AurelionSol", "Blitzcrank", "Brand",
    ]
    for index, name in enumerate(names):
        im = Image.new("RGB", (64, 64), (30 + (index * 17) % 190, 80, 180))
        draw = ImageDraw.Draw(im)
        draw.ellipse((5, 5, 59, 59), outline=(240, 220, 60), width=4)
        draw.text((18, 25), str(index), fill="white")
        im.save(raw / "champion" / f"{name}.png")
    Image.new("RGB", (512, 512), (90, 120, 90)).save(raw / "map" / "map11.png")
    meta = {
        "version": "smoke",
        "champions": names,
        "n_champions": len(names),
        "failed": [],
        "transformers": ["Aatrox"],
        "downloaded_at": "smoke",
    }
    (raw / "assets_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def make_config(path: Path) -> None:
    path.write_text(
        """
name: smoke
data_version: smoke
canvas: 512
icon_size: [18, 22]
frames_per_scene: 3
splits:
  train: {scenes: 1}
  val: {scenes: 1}
  test: {scenes: 1}
  ft: {scenes: 1}
  test_shift: {scenes: 1}
occlusion_prob:
  none: [1, 0, 0, 0]
  graded: [0.5, 0.25, 0.15, 0.10]
train:
  model: yolov8n.pt
  imgsz: 512
  batch: 2
  workers: 0
  epochs: 1
  optimizer: AdamW
  lr0: 0.001
  weight_decay: 0.0005
  patience: 5
  seed: 42
  mosaic: false
  pretrained: true
eval:
  conf: 0.001
  iou: 0.7
  max_det: 100
  multi_label: true
  iou_range: [0.5, 0.95]
  warmup: 2
""".strip()
        + "\n",
        encoding="utf-8",
    )


def make_prediction_payload(root: Path, split: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    preds = {}
    for meta_path in sorted((root / "meta" / split).glob("*.json")):
        sid = meta_path.stem
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rows = []
        for index, hero in enumerate(meta["heroes"]):
            x, y, w, h = map(float, (hero["x"], hero["y"], hero["w"], hero["h"]))
            cls = int(hero["cls"])
            if int(hero["occ_level"]) == 3:
                # A low-confidence prediction inside a fully occluded ignore region.
                rows.append([cls, 0.12, x - w / 2, y - h / 2, x + w / 2, y + h / 2])
                continue
            if index == 0:
                cls = (cls + 1) % 10  # deterministic class-confusion pair
            confidence = float(rng.choice([0.95, 0.72, 0.44]))
            shift = float(rng.uniform(-0.4, 0.4))
            rows.append(
                [
                    float(cls),
                    confidence,
                    x - w / 2 + shift,
                    y - h / 2 - shift,
                    x + w / 2 + shift,
                    y + h / 2 - shift,
                ]
            )
        # A duplicate high-confidence label and a low-confidence background box.
        if rows:
            rows.append(list(rows[0]))
        rows.append([0.0, 0.15, 20.0, 20.0, 40.0, 40.0])
        preds[sid] = rows
    return {
        "root": str(root),
        "split": split,
        "imgsz": 512,
        "slices": 1,
        "latency_ms": {"median": 1.0, "mean": 1.0, "p95": 1.0, "n": len(preds), "device": "cpu"},
        "preds": preds,
    }


def write_predictions(base: Path) -> None:
    synthetic = base / "data" / "synth"
    controlled = base / "controlled"
    runs = base / "runs"
    pred_dir = base / "preds"
    for run_dir in ("B_occ", "C_1024", "D_finetune"):
        (runs / run_dir).mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    for index, run_dir in enumerate(("B_occ", "C_1024", "D_finetune")):
        payload = make_prediction_payload(synthetic, "test", 100 + index)
        (runs / run_dir / "pred_test.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
    for run in ("B", "C", "D"):
        for condition_index, condition in enumerate(("color", "scale", "blur", "jpeg", "all")):
            seed = 200 + 1000 * ("BCD".index(run)) + 10 * condition_index
            payload = make_prediction_payload(controlled, condition, seed)
            (pred_dir / f"{run}_{condition}.json").write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="moba_smoke_") as tmp:
        base = Path(tmp)
        raw = base / "raw"
        make_assets(raw)
        config = base / "smoke.yaml"
        make_config(config)
        synth = base / "data" / "synth"
        degraded = base / "data" / "synth_degraded"
        for split, seed, occ, out in [
            ("train", 42, "graded", synth),
            ("val", 100, "graded", synth),
            ("test", 200, "graded", synth),
        ]:
            run(
                [
                    PYTHON, str(SRC / "generate.py"), "--config", str(config),
                    "--split", split, "--seed", str(seed), "--occlusion", occ,
                    "--out", str(out), "--raw", str(raw),
                ]
            )
        for split, seed in [("ft", 300), ("test_shift", 400)]:
            run(
                [
                    PYTHON, str(SRC / "generate.py"), "--config", str(config),
                    "--split", split, "--seed", str(seed), "--degrade",
                    "--out", str(degraded), "--raw", str(raw),
                ]
            )
        run([PYTHON, str(SRC / "prepare.py"), "--root", str(base / "data")])
        controlled = base / "controlled"
        run(
            [
                PYTHON, str(SRC / "make_controlled_degradations.py"),
                "--source-root", str(synth), "--out", str(controlled), "--split", "test",
            ]
        )
        write_predictions(base)
        metrics = base / "metrics"
        tracking = base / "tracking"
        run(
            [
                PYTHON, str(SRC / "analyze_metrics.py"),
                "--source-root", str(synth),
                "--controlled-root", str(controlled),
                "--original-runs", str(base / "runs"),
                "--pred-dir", str(base / "preds"),
                "--out", str(metrics),
                "--bootstrap", "5",
            ]
        )
        run(
            [
                PYTHON, str(SRC / "trajectory_eval.py"),
                "--source-root", str(synth),
                "--controlled-root", str(controlled),
                "--original-runs", str(base / "runs"),
                "--pred-dir", str(base / "preds"),
                "--out", str(tracking),
                "--conf", "0.25",
            ]
        )
        metrics_records = json.loads((metrics / "controlled_metrics.json").read_text(encoding="utf-8"))
        tracking_records = json.loads((tracking / "tracking_metrics.json").read_text(encoding="utf-8"))
        assert len(metrics_records) == 18, len(metrics_records)
        assert len(tracking_records) == 18, len(tracking_records)
        assert metrics_records[0]["mAP50"] is not None
        assert all(0 <= row["mAP50"] <= 1 for row in metrics_records)
        # evaluate.py CLI
        run([PYTHON, str(SRC / "evaluate.py"), "--pred", str(base / "runs" / "B_occ" / "pred_test.json"), "--out", str(base / "eval_B.json")])
        assert (base / "eval_B.json").exists()
        # visualize.py CLI
        run([PYTHON, str(SRC / "visualize.py"), str(synth / "images" / "test"), str(synth / "labels" / "test"), str(base / "vis.png"), "3"])
        assert (base / "vis.png").exists()
        # make_final_figures.py CLI
        legacy = base / "legacy.png"
        cv2.imwrite(str(legacy), np.full((256, 256, 3), 230, dtype=np.uint8))
        figures = base / "figures"
        run(
            [
                PYTHON, str(SRC / "make_final_figures.py"),
                "--source-root", str(synth),
                "--controlled-root", str(controlled),
                "--metrics", str(metrics / "controlled_metrics.json"),
                "--detailed", str(metrics / "detailed_analysis.json"),
                "--tracking", str(tracking / "tracking_metrics.json"),
                "--legacy-figure", str(legacy),
                "--out", str(figures),
            ]
        )
        pngs = sorted(figures.glob("fig*.png"))
        assert len(pngs) == 8, len(pngs)
        print(json.dumps({"status": "OK", "figures": [p.name for p in pngs]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
