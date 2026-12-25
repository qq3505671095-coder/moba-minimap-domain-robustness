"""Generate figures used in the final report from local experiment artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def setup_font() -> None:
    candidates = [
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    ]
    for path in candidates:
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            name = font_manager.FontProperties(fname=str(path)).get_name()
            plt.rcParams["font.family"] = name
            break
    else:
        available = {font.name for font in font_manager.fontManager.ttflist}
        for family in ["Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "SimHei", "Microsoft YaHei"]:
            if family in available:
                plt.rcParams["font.family"] = family
                break
    plt.rcParams["axes.unicode_minus"] = False


CONDITIONS = ["clean", "color", "scale", "blur", "jpeg", "all"]
COND_LABELS = ["干净", "色调", "缩放", "模糊", "JPEG", "组合"]
RUNS = ["B", "C", "D"]
RUN_LABELS = {
    "B": "B：512 + 遮挡增强",
    "C": "C：1024 + 遮挡增强",
    "D": "D：C + 跨域微调",
}
COLORS = {"B": "#4C78A8", "C": "#F58518", "D": "#54A24B"}


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def box(ax, x, y, w, h, title, body, color):
    rect = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.45,rounding_size=1.1",
        linewidth=1.1, edgecolor=color, facecolor=color + "12",
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=8.4, weight="bold")
    ax.text(x + w / 2, y + h * 0.28, body, ha="center", va="center", fontsize=7.1, color="#333333")


def arrow(ax, x1, y1, x2, y2, color="#555555"):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
            linewidth=1.1, color=color, shrinkA=0, shrinkB=0,
        )
    )


def make_pipeline(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.25, 4.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    blue, orange, green, purple = "#4C78A8", "#D97706", "#3B8C6E", "#6B5B95"
    ax.text(1, 96, "数据与划分", fontsize=9.5, weight="bold", color=blue)
    box(ax, 1, 72, 22, 17, "DataDragon 16.23.1", "173 英雄头像\n召唤师峡谷底图", blue)
    box(ax, 29, 72, 23, 17, "程序化合成", "10,800 帧 · 1,080 场景\n166 类 · 场景随机游走", blue)
    box(ax, 58, 72, 40, 17, "场景级互斥切分", "train 8,000 / val 1,000 / test 1,000\nmixed-shift 500 / ft 300", blue)
    arrow(ax, 23.4, 80.5, 28.6, 80.5)
    arrow(ax, 52.4, 80.5, 57.6, 80.5)

    ax.text(1, 63, "受控退化与检测", fontsize=9.5, weight="bold", color=orange)
    box(ax, 1, 41, 22, 17, "干净测试帧", "1,000 帧 · 100 场景\n9,030 个有效英雄框", orange)
    box(ax, 29, 41, 23, 17, "五种受控退化", "色调 / 缩放 / 模糊 / JPEG\n以及四者组合 all", orange)
    box(ax, 58, 41, 40, 17, "检测模型", "B：512 + 遮挡增强；C：1024\nD：1024 + 300 帧跨域微调", orange)
    arrow(ax, 23.4, 49.5, 28.6, 49.5)
    arrow(ax, 52.4, 49.5, 57.6, 49.5)

    ax.text(1, 31.5, "统一评测", fontsize=9.5, weight="bold", color=green)
    box(ax, 1, 9, 22, 17, "检测与定位", "mAP@0.5 / mAP@0.5:0.95\n中心点像素误差", green)
    box(ax, 29, 9, 23, 17, "统计与校准", "场景级 bootstrap CI\n阈值、ECE、Brier、混淆对", green)
    box(ax, 58, 9, 40, 17, "轨迹连续性", "匈牙利匹配 · 最大间隔 2 帧\nID 切换、长轨迹覆盖、EMA", green)
    arrow(ax, 12, 40.5, 12, 27.0)
    arrow(ax, 40.5, 40.5, 40.5, 27.0)
    arrow(ax, 78, 40.5, 78, 27.0)
    save(fig, out / "fig01_pipeline.png")


def find_example(source_root: Path, sample_id: str | None = None):
    meta_dir = source_root / "meta" / "test"
    best = None
    paths = sorted(meta_dir.glob("*.json"))
    if sample_id:
        paths = [meta_dir / f"{sample_id}.json"]
    for path in paths:
        meta = json.loads(path.read_text(encoding="utf-8"))
        heroes = meta["heroes"]
        for hero in heroes:
            if int(hero["occ_level"]) != 0:
                continue
            if not (175 <= float(hero["x"]) <= 335 and 175 <= float(hero["y"]) <= 335):
                continue
            if float(hero["size"]) < 20:
                continue
            near = sum(
                1 for other in heroes
                if other is not hero and np.hypot(other["x"] - hero["x"], other["y"] - hero["y"]) < 125
            )
            score = near + 0.02 * float(hero["size"])
            if best is None or score > best[0]:
                best = (score, path.stem, str(hero["name"]))
    if best is None:
        # Fallback for tiny smoke-test datasets without an ideal centered hero.
        for path in paths:
            meta = json.loads(path.read_text(encoding="utf-8"))
            heroes = [hero for hero in meta["heroes"] if int(hero["occ_level"]) != 3]
            if heroes:
                hero = heroes[0]
                return path.stem, str(hero["name"])
        raise RuntimeError("No labelled example frame found")
    return best[1], best[2]


def crop_panel(image_path: Path, x: float, y: float, w: float, h: float, half: int = 82):
    image = cv2.imread(str(image_path))
    height, width = image.shape[:2]
    cx, cy = int(round(x)), int(round(y))
    x0, y0 = cx - half, cy - half
    x1, y1 = cx + half, cy + half
    crop = np.zeros((2 * half, 2 * half, 3), dtype=np.uint8)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x1, width), min(y1, height)
    if sx1 > sx0 and sy1 > sy0:
        crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image[sy0:sy1, sx0:sx1]
    bx1, by1 = int(round(x - w / 2 - x0)), int(round(y - h / 2 - y0))
    bx2, by2 = int(round(x + w / 2 - x0)), int(round(y + h / 2 - y0))
    cv2.rectangle(crop, (bx1, by1), (bx2, by2), (0, 200, 0), 1)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def make_examples(source_root: Path, controlled_root: Path, out: Path) -> tuple[str, str]:
    sample_id, hero_name = find_example(source_root)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.25))
    for index, (condition, label, ax) in enumerate(zip(CONDITIONS, COND_LABELS, axes.flat)):
        if condition == "clean":
            root, split = source_root, "test"
        else:
            root, split = controlled_root, condition
        meta = json.loads((root / "meta" / split / f"{sample_id}.json").read_text(encoding="utf-8"))
        hero = next(item for item in meta["heroes"] if str(item["name"]) == hero_name)
        panel = crop_panel(
            root / "images" / split / f"{sample_id}.png",
            float(hero["x"]), float(hero["y"]), float(hero["w"]), float(hero["h"]),
        )
        ax.imshow(panel, interpolation="nearest")
        ax.set_title(f"({'abcdef'[index]}) {label}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
            spine.set_color("#888888")
    fig.text(0.5, 0.015, f"示例：{sample_id}，英雄 {hero_name}；绿色框为真值框", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=1.0, w_pad=0.7)
    save(fig, out / "fig02_controlled_examples.png")
    return sample_id, hero_name


def load_controlled(metrics_path: Path):
    records = json.loads(metrics_path.read_text(encoding="utf-8"))
    data = {}
    for record in records:
        data[(record["run"], record["condition"])] = record
    return data


def make_controlled_curves(data, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75))
    x = np.arange(len(CONDITIONS))
    for ax, field, title in [
        (axes[0], "mAP50", "(a) mAP@0.5"),
        (axes[1], "mAP50_95", "(b) mAP@0.5:0.95"),
    ]:
        ax.axvspan(3.55, 4.45, color="#F4A261", alpha=0.13)
        ax.axvspan(4.55, 5.45, color="#E76F51", alpha=0.13)
        for run in RUNS:
            y = [data[(run, condition)][field] for condition in CONDITIONS]
            ax.plot(
                x, y, marker="o", markersize=4.2, linewidth=1.7,
                color=COLORS[run], label=RUN_LABELS[run],
            )
            for idx in (0, 4, 5):
                offset = 0.018 if run != "D" else -0.040
                ax.annotate(
                    f"{y[idx]:.3f}", (x[idx], y[idx]), xytext=(0, 8 if offset > 0 else -12),
                    textcoords="offset points", ha="center", fontsize=6.8, color=COLORS[run],
                )
        ax.set_xticks(x)
        ax.set_xticklabels(COND_LABELS, fontsize=8.5)
        ax.set_ylim(0.16, 1.03)
        ax.set_ylabel("指标值", fontsize=9)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", linewidth=0.45, alpha=0.45)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7.6, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.10, 1, 1), w_pad=1.2)
    save(fig, out / "fig03_controlled_curves.png")


def make_calibration(detailed, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85))
    keys = [("C_clean", "C 干净", "#F58518"), ("D_clean", "D 干净", "#54A24B"), ("D_all", "D 组合退化", "#E45756")]
    ax = axes[0]
    ax.plot([0.1, 1], [0.1, 1], linestyle="--", linewidth=0.9, color="#888888", label="理想校准")
    for key, label, color in keys:
        reliability = detailed[key]["thresholds"]["reliability"]
        xs = [row["avg_conf"] for row in reliability]
        ys = [row["accuracy"] for row in reliability]
        ece = detailed[key]["thresholds"]["ece"]
        ax.plot(xs, ys, marker="o", markersize=3.3, linewidth=1.4, color=color, label=f"{label} (ECE={ece:.3f})")
    ax.set_xlim(0.1, 1.0)
    ax.set_ylim(0, 1)
    ax.set_xlabel("平均置信度", fontsize=8.5)
    ax.set_ylabel("检测准确率", fontsize=8.5)
    ax.set_title("(a) 可靠性曲线（置信度≥0.1）", fontsize=9.2)
    ax.grid(linewidth=0.4, alpha=0.35)
    ax.legend(fontsize=6.4, frameon=False, loc="upper left")
    ax.tick_params(labelsize=7.6)

    ax = axes[1]
    for key, label, color in keys:
        thresholds = detailed[key]["thresholds"]["thresholds"]
        xs = [row["threshold"] for row in thresholds]
        ys = [row["f1"] for row in thresholds]
        best = max(thresholds, key=lambda row: row["f1"])
        ax.plot(xs, ys, marker="o", markersize=3.2, linewidth=1.4, color=color, label=label)
        ax.scatter([best["threshold"]], [best["f1"]], marker="*", s=55, color=color, edgecolor="white", linewidth=0.5, zorder=5)
        ax.annotate(
            f"{best['threshold']:.1f}/{best['f1']:.3f}",
            (best["threshold"], best["f1"]), xytext=(0, 8), textcoords="offset points",
            ha="center", fontsize=6.3, color=color,
        )
    ax.set_xlabel("置信度阈值", fontsize=8.5)
    ax.set_ylabel("F1", fontsize=8.5)
    ax.set_title("(b) 阈值—F1（星号为最优点）", fontsize=9.2)
    ax.set_xticks(np.arange(0.1, 1.0, 0.1))
    ax.tick_params(labelsize=7.6)
    ax.grid(linewidth=0.4, alpha=0.35)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    for spine in ("top", "right"):
        for axis in axes:
            axis.spines[spine].set_visible(False)
    fig.tight_layout(w_pad=1.2)
    save(fig, out / "fig04_calibration_threshold.png")


def make_confusions(detailed, out: Path) -> None:
    pairs = detailed["D_all"]["top_confusions"][:12]
    labels = [
        f"{'其他类' if row['gt'] == 'other' else row['gt']} → {'其他类' if row['pred'] == 'other' else row['pred']}"
        for row in pairs
    ]
    counts = [row["count"] for row in pairs]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    y = np.arange(len(pairs))
    colors = plt.cm.OrRd(np.linspace(0.27, 0.78, len(pairs)))
    ax.barh(y, counts, color=colors, edgecolor="#4D4D4D", linewidth=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("位置匹配但类别判错的次数", fontsize=8.5)
    ax.set_title("D 组在组合受控退化集上的主要类别混淆", fontsize=9.5)
    ax.tick_params(axis="x", labelsize=7.6)
    for idx, value in enumerate(counts):
        ax.text(value + 1.3, idx, str(value), va="center", fontsize=7.4)
    ax.set_xlim(0, max(counts) * 1.12)
    ax.grid(axis="x", linewidth=0.4, alpha=0.35)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    save(fig, out / "fig05_confusions.png")


def make_tracking(out: Path, tracking_path: Path) -> None:
    records = json.loads(tracking_path.read_text(encoding="utf-8"))
    data = {(row["run"], row["condition"]): row for row in records}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    x = np.arange(len(CONDITIONS))
    metric_defs = [
        ("detection_match_rate", "(a) 匹配率", "匹配率"),
        ("dominant_track_consistency", "(b) 主轨迹一致性", "一致性"),
        ("long_track_coverage", "(c) 长轨迹覆盖率", "覆盖率"),
    ]
    for ax, (field, title, ylabel) in zip(axes.flat[:3], metric_defs):
        for run in RUNS:
            y = [data[(run, condition)][field] for condition in CONDITIONS]
            ax.plot(x, y, marker="o", markersize=3.5, linewidth=1.45, color=COLORS[run], label=run)
        ax.set_title(title, fontsize=9.2)
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(COND_LABELS, fontsize=7.6)
        ax.set_ylim(0, 1.03)
        ax.grid(axis="y", linewidth=0.38, alpha=0.4)
        ax.tick_params(axis="y", labelsize=7.4)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    ax = axes.flat[3]
    for run in RUNS:
        y = [
            100.0 * data[(run, condition)]["id_switches"] / max(data[(run, condition)]["gt_matched_detections"], 1)
            for condition in CONDITIONS
        ]
        ax.plot(x, y, marker="o", markersize=3.5, linewidth=1.45, color=COLORS[run], label=run)
    ax.set_title("(d) ID 切换率", fontsize=9.2)
    ax.set_ylabel("每百个匹配检测的切换数", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels(COND_LABELS, fontsize=7.6)
    ax.grid(axis="y", linewidth=0.38, alpha=0.4)
    ax.tick_params(labelsize=7.4)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, -0.015))
    fig.tight_layout(rect=(0, 0.055, 1, 1), h_pad=1.2, w_pad=1.2)
    save(fig, out / "fig06_tracking_metrics.png")

    fig, ax = plt.subplots(figsize=(7.2, 2.75))
    chosen = [("C", "clean", "C 干净", "#F58518"), ("D", "clean", "D 干净", "#54A24B"), ("D", "all", "D 组合退化", "#E45756")]
    alphas = [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2]
    for run, condition, label, color in chosen:
        record = data[(run, condition)]
        values = [record["ema_center_error"][str(alpha)]["mean"] for alpha in alphas]
        ax.plot(alphas, values, marker="o", markersize=4.0, linewidth=1.5, color=color, label=label)
    ax.axvline(1.0, color="#555555", linestyle="--", linewidth=0.8)
    ax.text(0.985, ax.get_ylim()[1] * 0.92, "α=1.0：不平滑", ha="right", va="top", fontsize=7.5, color="#555555")
    ax.invert_xaxis()
    ax.set_xlabel("EMA 平滑系数 α（1.0 为原始检测）", fontsize=8.5)
    ax.set_ylabel("中心误差均值 / px", fontsize=8.5)
    ax.set_title("EMA 平滑系数对中心定位误差的影响", fontsize=9.5)
    ax.grid(axis="y", linewidth=0.4, alpha=0.4)
    ax.legend(fontsize=7.3, frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    save(fig, out / "fig07_ema_alpha.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--controlled-root", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--detailed", required=True)
    parser.add_argument("--tracking", required=True)
    parser.add_argument("--legacy-figure", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    setup_font()
    source_root = Path(args.source_root)
    controlled_root = Path(args.controlled_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    make_pipeline(out)
    sample_id, hero_name = make_examples(source_root, controlled_root, out)
    controlled = load_controlled(Path(args.metrics))
    make_controlled_curves(controlled, out)
    detailed = json.loads(Path(args.detailed).read_text(encoding="utf-8"))
    make_calibration(detailed, out)
    make_confusions(detailed, out)
    make_tracking(out, Path(args.tracking))
    legacy = Path(args.legacy_figure)
    image = cv2.imread(str(legacy))
    if image is None:
        raise FileNotFoundError(f"Could not read legacy figure: {legacy}")
    cv2.imwrite(str(out / "fig08_qualitative.png"), image)
    print(json.dumps({"out": str(out), "example_sample": sample_id, "example_hero": hero_name}, ensure_ascii=False))


if __name__ == "__main__":
    main()
