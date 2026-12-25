# 结果文件说明

- `controlled_metrics.csv/.json`：B/C/D 在 clean、color、scale、blur、jpeg、all 六种条件下的 mAP@0.5、mAP@0.5:0.95、中心点误差、预测数量与 clean/all 的 200 次场景级 bootstrap 95% CI。
- `detailed_analysis.json`：C clean、D clean、D all 的置信度阈值表、可靠性分箱、ECE/Brier、前 20 个类别混淆对与 AP@0.5 最低的 20 个类别。
- `tracking_metrics.csv/.json`：置信度 0.25、跨类 NMS 后，同类别匈牙利关联与 EMA 的匹配率、ID 切换、碎片化、主轨迹一致性、长轨迹覆盖率、原始/EMA 中心误差以及各 α 的完整结果。
- `legacy_numbers.json`：前两次作业阶段 A–E、YOLO11s、RT-DETR-L、模板匹配与 512 微调对照的原始汇总指标，用于论文基线章节复核。

所有数值均由本地实验脚本生成；仓库不包含模型权重与完整数据。
