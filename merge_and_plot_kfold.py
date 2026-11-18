import json
import os
import numpy as np
from plot_kfold_comparison import plot_metrics

save_dir = "./weights/kfold_5"
f123 = os.path.join(save_dir, "kfold_metrics_folds_1_2_3.json")
f45 = os.path.join(save_dir, "kfold_metrics_folds_4_5.json")

with open(f123, "r", encoding="utf-8") as f:
    d1 = json.load(f)
with open(f45, "r", encoding="utf-8") as f:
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

with open(os.path.join(save_dir, "raw_summary.txt"), "w", encoding="utf-8") as f:
    f.write("=== HAM TAHMIN (RAW) 5-FOLD SONUCLARI ===\n")
    for rec in all_folds:
        r = rec["raw"]
        f.write(f"Fold {rec['fold']} (Epoch {rec['epoch']}): MAE={r['MAE']:.6f}, MSE={r['MSE']:.6f}, R2={r['R2']:.6f}, PLCC={r['PLCC']:.6f}, SRCC={r['SRCC']:.6f}\n")
    f.write(f"\nHam MAE (Mean +- Std): {raw_mean:.6f} +- {raw_std:.6f}\n")

with open(os.path.join(save_dir, "calibrated_summary.txt"), "w", encoding="utf-8") as f:
    f.write("=== KALIBRE EDILMIS (1-5 MOS) 5-FOLD SONUCLARI ===\n")
    for rec in all_folds:
        c = rec["cal"]
        f.write(f"Fold {rec['fold']} (Epoch {rec['epoch']}): MAE={c['MAE']:.6f}, MSE={c['MSE']:.6f}, R2={c['R2']:.6f}, PLCC={c['PLCC']:.6f}, SRCC={c['SRCC']:.6f}\n")
    f.write(f"\nKalibre MAE (Mean +- Std): {cal_mean:.6f} +- {cal_std:.6f}\n")

print(f"5-Fold Birlesik Ozet Hazir! Kalibre MAE: {cal_mean:.6f} +- {cal_std:.6f}")
plot_metrics(merged_json, os.path.join(save_dir, "plots"))
