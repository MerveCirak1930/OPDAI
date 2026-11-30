import json
import os
import numpy as np
from plot_kfold_comparison import plot_metrics

save_dir = "./weights/kfold_5"
with open(os.path.join(save_dir, "kfold_metrics_folds_1_2_3.json"), "r", encoding="utf-8") as f:
    d1 = json.load(f)
with open(os.path.join(save_dir, "kfold_metrics_folds_4_5.json"), "r", encoding="utf-8") as f:
    d2 = json.load(f)

all_folds = sorted(d1["folds"] + d2["folds"], key=lambda x: x["fold"])
all_scatter = sorted(d1["scatter"] + d2["scatter"], key=lambda x: x["fold"])

raw_maes = [x["raw"]["MAE"] for x in all_folds]
cal_maes = [x["cal"]["MAE"] for x in all_folds]
raw_mean, raw_std = float(np.mean(raw_maes)), float(np.std(raw_maes))
cal_mean, cal_std = float(np.mean(cal_maes)), float(np.std(cal_maes))

merged_json = os.path.join(save_dir, "kfold_metrics.json")
with open(merged_json, "w", encoding="utf-8") as jf:
    json.dump({
        "folds": all_folds,
        "scatter": all_scatter,
        "summary": {
            "raw_MAE_mean": raw_mean, "raw_MAE_std": raw_std,
            "cal_MAE_mean": cal_mean, "cal_MAE_std": cal_std,
        }
    }, jf, indent=2)

for title, key, fname, m_mean, m_std in [
    ("HAM TAHMIN (RAW)", "raw", "raw_summary.txt", raw_mean, raw_std),
    ("KALIBRE EDILMIS (1-5 MOS)", "cal", "calibrated_summary.txt", cal_mean, cal_std),
]:
    lines = [f"=== {title} 5-FOLD SONUCLARI ==="]
    for rec in all_folds:
        m = rec[key]
        lines.append(f"Fold {rec['fold']} (Epoch {rec['epoch']}): MAE={m['MAE']:.6f}, MSE={m['MSE']:.6f}, R2={m['R2']:.6f}, PLCC={m['PLCC']:.6f}, SRCC={m['SRCC']:.6f}")
    lines.append(f"\nMAE (Mean +- Std): {m_mean:.6f} +- {m_std:.6f}")
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(save_dir, fname), "w", encoding="utf-8") as f:
        f.write(text + "\n")

plot_metrics(merged_json, os.path.join(save_dir, "plots"))
print("\n6 adet 300 DPI tez grafigi kaydedildi: weights/kfold_5/plots/")
