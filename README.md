# MOBA 小地图英雄检测：受控退化、校准与轨迹连续性

本仓库是《计算机视觉导论》期末论文《面向MOBA小地图英雄位置识别的合成数据检测与域鲁棒性研究》的脱敏复现代码与结果汇总。项目研究 512×512 MOBA 小地图中的英雄头像检测（约 18–22 像素），重点回答三个问题：

1. 组合域偏移究竟由哪种退化主导；
2. 1024 输入、跨域微调与 512 输入之间如何取舍；
3. 检测结果接入匈牙利关联与 EMA 平滑后，轨迹是否真的更稳定。

完整训练集、测试集、图像素材、模型权重与预测 JSON 因体积和第三方素材条款未上传；本仓库保留代码、配置、小型样例、汇总表与全部关键实验数字。

## 主要结果

受控退化集基于同一批 1,000 张合成测试帧（100 个场景、9,030 个有效英雄框）构建，包含 `color`、`scale`、`blur`、`jpeg` 与 `all` 五种条件。三个检测配置为：

- **B**：YOLOv8n，512 输入，分级遮挡增强；
- **C**：YOLOv8n，1024 输入，分级遮挡增强；
- **D**：C 在 300 帧混合域偏移帧上跨域微调（冻结前 10 层，15 轮）。

关键 mAP@0.5：

| 配置 | clean | color | scale | blur | jpeg | all |
|---|---:|---:|---:|---:|---:|---:|
| B | 0.9566 | 0.9487 | 0.9539 | 0.9417 | 0.7815 | 0.6026 |
| C | 0.9806 | 0.9774 | 0.9741 | 0.8692 | 0.7154 | **0.2452** |
| D | 0.8990 | 0.8875 | 0.9359 | 0.9148 | 0.7044 | **0.6448** |

主要观察：

- JPEG 是单个退化因素中的主导因素；缩放主要损害高 IoU 定位（mAP@0.5:0.95 与中心点误差），对 mAP@0.5 影响较小。
- C 在 clean 上最高（0.9806），但在 `all` 上跌至 0.2452；D 通过 300 帧混合退化微调把 `all` 拉回 0.6448，代价是 clean 降至 0.8990。
- 置信度阈值与校准分析显示：C clean 在阈值 0.5 取得 F1=0.9734、ECE=0.0248；D 在 clean/all 上的最优 F1 阈值分别降至 0.3/0.4。
- 轨迹评测采用同类别匈牙利匹配（最大间隔 2 帧、门限 28 px）与逐轨迹 EMA。C clean 的匹配率 0.9854、主轨迹一致性 0.9783、长轨迹覆盖率 0.9477；C all 分别跌至 0.4882/0.7666/0.0673。
- EMA 在本任务中并未改善中心点误差：检测中心误差已经很小，而场景内随机游走导致平滑滞后。例如 D all 的原始误差 0.710 px，α=0.5 时升至 2.640 px。因此不建议在低噪声检测轨迹上直接做 EMA 平滑。

完整数值见 `results/controlled_metrics.csv`、`results/detailed_analysis.json` 与 `results/tracking_metrics.csv`。

## 目录

```text
.
├── configs/
│   └── baseline.yaml
├── docs/
│   ├── GLOSSARY.md
│   └── adr/
├── figures/
│   └── fig01 ... fig08
├── results/
│   ├── controlled_metrics.csv / .json
│   ├── detailed_analysis.json
│   ├── tracking_metrics.csv / .json
│   └── legacy_numbers.json
├── samples/
│   ├── syn_test_0088_00_clean.png / .txt / .json
│   └── syn_test_0088_00_all.png / .txt / .json
├── tests/
│   └── smoke_test.py
├── src/
│   ├── generate.py
│   ├── prepare.py
│   ├── train.py
│   ├── predict.py
│   ├── evaluate.py
│   ├── make_controlled_degradations.py
│   ├── analyze_metrics.py
│   ├── trajectory_eval.py
│   ├── make_final_figures.py
│   └── ...
└── requirements.txt
```

## 复现流程

### 1. 环境

建议 Python 3.13 + CUDA 12.8，依赖见 `requirements.txt`。关键包：`torch==2.11.0+cu128`、`ultralytics==8.4.228`、`opencv-python==5.1.0.95`、`scipy==1.18.1`、`matplotlib==3.11.2`。

### 2. 数据与基础模型

完整流程从 DataDragon 官方素材开始：

```bash
python src/download_assets.py --out data/raw
python src/generate.py --split train --seed 42 --occlusion graded --out data/synth
python src/generate.py --split val --seed 100 --occlusion graded --out data/synth
python src/generate.py --split test --seed 200 --occlusion graded --out data/synth
python src/generate.py --split ft --seed 300 --degrade --out data/synth_degraded
python src/generate.py --split test_shift --seed 400 --degrade --out data/synth_degraded
python src/prepare.py --root data
```

训练与推理示例：

```bash
python src/train.py --run B_occ --data data/synth --imgsz 512
python src/train.py --run C_1024 --data data/synth --imgsz 1024 --batch 8
python src/train.py --run D_finetune --data data/synth_degraded --train-subdir ft \
  --weights runs/C_1024/weights/best.pt --freeze 10 --epochs 15 --lr0 0.0005 --imgsz 1024 --batch 8
python src/predict.py --weights runs/B_occ/weights/best.pt --root data/synth --split test --out runs/B_occ/pred_test.json --imgsz 512
```

### 3. 受控退化与统计

```bash
python src/make_controlled_degradations.py \
  --source-root data/synth --out data/controlled --split test

# 对 B/C/D 的对应权重分别预测 color/scale/blur/jpeg/all，随后运行：
python src/analyze_metrics.py \
  --source-root data/synth \
  --controlled-root data/controlled \
  --original-runs runs \
  --pred-dir experiments/preds \
  --out experiments/metrics \
  --bootstrap 200
```

### 4. 轨迹关联与 EMA

```bash
python src/trajectory_eval.py \
  --source-root data/synth \
  --controlled-root data/controlled \
  --original-runs runs \
  --pred-dir experiments/preds \
  --out experiments/tracking \
  --conf 0.25
```

评测口径：置信度≥0.25，先做跨类别 NMS（IoU=0.5）消除 multi-label 重复框；同一类别内按中心距离做匈牙利匹配，门限 28 px，允许 2 帧间隔；每场景以英雄名而非每帧数组下标作为真值身份。EMA 定义为 `s_t = α c_t + (1-α)s_{t-1}`，α=1 即不平滑。

### 5. 图表

`src/make_final_figures.py` 可根据本地数据和 `experiments/` 结果重建论文中的 8 幅图；字体、路径等参数见脚本头部注释。`figures/` 已随仓库给出成品。

### 6. 自检与烟雾测试

仓库自带不依赖完整数据与权重的端到端烟雾测试：

```bash
python tests/smoke_test.py
```

它会临时生成 10 个伪英雄素材与 1 场景小数据，实际执行 `generate.py → prepare.py →
make_controlled_degradations.py → evaluate.py → analyze_metrics.py → trajectory_eval.py →
visualize.py → make_final_figures.py`，并检查 18 条受控指标记录、18 条轨迹记录和 8 幅图是否产出。
该测试只需要 `numpy`、`opencv-python`、`scipy`、`matplotlib`、`Pillow` 与 `PyYAML`，不依赖
`torch`、`ultralytics` 或模型权重。

模型相关入口可以用真实本地权重单独检查：

```bash
python src/train.py --config configs/baseline.yaml --run smoke_train --data data/synth --val data/synth \
  --model yolov8n.pt --epochs 1 --batch 2 --imgsz 512
python src/predict.py --weights runs/smoke_train/weights/best.pt --root data/synth --split test \
  --out runs/smoke_train/pred_test.json --imgsz 512
python src/evaluate.py --pred runs/smoke_train/pred_test.json --out runs/smoke_train/metrics_test.json
```

本文实际在本地完成了上述 `train.py → predict.py → evaluate.py` 冒烟运行，并分别跑通了
`template_match.py`、`make_result_figure.py`、`visualize.py`、`collect_results.py` 与
`download_assets.py`（DataDragon 16.23.1 素材下载）。

## 数据与素材说明

- 合成数据由 Riot Games DataDragon 16.23.1 的英雄头像与召唤师峡谷底图程序化生成；DataDragon 原始素材与生成图像的再分发应遵循 Riot 的相应条款。
- 仓库中的 `samples/` 仅保留同一测试帧的干净版与组合退化版各 1 张，用于说明标签格式，不代表完整数据。
- 论文中的合成数据、受控退化集与运行指标均在本地单卡环境（NVIDIA GeForce RTX 4060 Laptop GPU，8 GB）生成与计算。

## 局限

本研究仅覆盖合成与合成退化数据，不声称真实录屏性能；退化参数是录屏压缩、界面缩放、模糊和色调变化的参数化近似。完整数据规模、更高次数的场景级 bootstrap、模型权重与更多随机种子可在本地数据补齐后继续扩展。
