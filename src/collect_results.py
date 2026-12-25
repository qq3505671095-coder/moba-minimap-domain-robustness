"""汇总 runs/*/metrics_*.json 为 numbers.json，供报告填表与正文引用。"""
import json
import os

RUNS = {
    "A": "runs/A_baseline", "B": "runs/B_occ", "C": "runs/C_1024", "D": "runs/D_finetune",
    "E": "runs/E_slice", "Y11s": "runs/Y11s", "RTDETR": "runs/RTDETR_L", "TM": "runs/tm", "AFT": "runs/AFT",
}


def load(run, split):
    p = os.path.join(RUNS[run], f"metrics_{split}.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main():
    out = {}
    for run in RUNS:
        for split in ("test", "shift"):
            m = load(run, split)
            if m:
                out[f"{run}_{split}"] = {k: m[k] for k in ("mAP50", "mAP50-95", "center_err_px", "latency_ms",
                                                            "n_gt", "n_pred", "imgsz", "slices", "error_analysis")}
    prep = json.load(open("data/manifests/prepare_report.json", encoding="utf-8"))
    out["prepare"] = prep
    json.dump(out, open("runs/numbers.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for k, v in out.items():
        if k == "prepare":
            print("prepare", v["n_groups"], v["frames"], "dup", v["near_duplicate_hits"])
            continue
        ce = v["center_err_px"]
        print(f"{k:12s} mAP50={v['mAP50']:.3f} mAP50-95={v['mAP50-95']:.3f} "
              f"CE={ce['mean'] if ce['mean'] is None else round(ce['mean'], 2)} lat={v['latency_ms']['median']:.1f}ms "
              f"preds={v['n_pred']}")
        print("   errors:", {k2: f"{v['error_analysis']['counts'][k2]}({v['error_analysis']['shares'][k2]:.0%})" for k2 in v["error_analysis"]["counts"]},
              "correct", v["error_analysis"]["n_correct"])


if __name__ == "__main__":
    main()
