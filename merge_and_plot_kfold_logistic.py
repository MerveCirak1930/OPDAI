import json
import os
import numpy as np
import matplotlib.pyplot as plt
from plot_kfold_comparison import plot_metrics

save_dir = "./weights/kfold_5_logistic"
json_files = ("kfold_metrics_folds_1_2.json", "kfold_metrics_folds_3_4.json", "kfold_metrics_folds_5.json")

all_folds = []
all_scatter = []
for jf_name in json_files:
    with open(os.path.join(save_dir, jf_name), "r", encoding="utf-8") as f:
        d = json.load(f)
        all_folds.extend(d["folds"])
        all_scatter.extend(d["scatter"])

all_folds = sorted(all_folds, key=lambda x: x["fold"])
all_scatter = sorted(all_scatter, key=lambda x: x["fold"])

raw_maes = tuple(x["raw"]["MAE"] for x in all_folds)
cal_maes = tuple(x["cal"]["MAE"] for x in all_folds)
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

for title, key, fname, m_mean, m_std in (
    ("HAM TAHMIN (RAW)", "raw", "raw_summary.txt", raw_mean, raw_std),
    ("LOJISTIK KALIBRE (1-5 MOS)", "cal", "calibrated_summary.txt", cal_mean, cal_std),
):
    lines = list((f"=== {title} 5-FOLD SONUCLARI ===",))
    for rec in all_folds:
        m = rec[key]
        lines.append(f"Fold {rec['fold']} (Epoch {rec['epoch']}): MAE={m['MAE']:.6f}, MSE={m['MSE']:.6f}, R2={m['R2']:.6f}, PLCC={m['PLCC']:.6f}, SRCC={m['SRCC']:.6f}")
    lines.append(f"\nMAE (Mean +- Std): {m_mean:.6f} +- {m_std:.6f}")
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(save_dir, fname), "w", encoding="utf-8") as f:
        f.write(text + "\n")

plots_dir = os.path.join(save_dir, "plots")
plot_metrics(merged_json, plots_dir)

labels = tuple("Fold " + str(x["fold"]) for x in all_folds) + ("5-Fold\nMean ± Std",)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
x = np.arange(len(labels))

ax1.bar(x, raw_maes + (raw_mean,), yerr=(0, 0, 0, 0, 0, raw_std), capsize=6, color=("#D9534F",)*5 + ("#A93226",), edgecolor="black", alpha=0.88, error_kw=dict(lw=2, capthick=2))
ax1.set_ylim(min(raw_maes) - 1.2, max(raw_maes) + 1.2)
ax1.set_xticks(x); ax1.set_xticklabels(labels, fontweight="bold")
ax1.set_ylabel("MAE (Ham Ölçek)", fontweight="bold"); ax1.set_title("Ham Tahmin (Raw Output) MAE", fontweight="bold")
ax1.grid(axis="y", linestyle="--", alpha=0.4)
for i, v in enumerate(raw_maes):
    ax1.text(i, v + 0.08, f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")
ax1.text(5, raw_mean + raw_std + 0.12, f"{raw_mean:.4f}\n±{raw_std:.4f}", ha="center", fontsize=9, fontweight="bold", color="#7B241C")

ax2.bar(x, cal_maes + (cal_mean,), yerr=(0, 0, 0, 0, 0, cal_std), capsize=6, color=("#16A085",)*5 + ("#0E6251",), edgecolor="black", alpha=0.88, error_kw=dict(lw=2, capthick=2))
ax2.set_ylim(0.0, max(cal_maes) * 1.32)
ax2.set_xticks(x); ax2.set_xticklabels(labels, fontweight="bold")
ax2.set_ylabel("MAE (1–5 MOS Ölçeği)", fontweight="bold"); ax2.set_title("Lojistik Kalibre (1–5 MOS) MAE", fontweight="bold")
ax2.grid(axis="y", linestyle="--", alpha=0.4)
for i, v in enumerate(cal_maes):
    ax2.text(i, v + max(cal_maes) * 0.03, f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")
ax2.text(5, cal_mean + cal_std + max(cal_maes) * 0.04, f"{cal_mean:.4f}\n±{cal_std:.4f}", ha="center", fontsize=9, fontweight="bold", color="#0B5345")

plt.suptitle("Lojistik Kalibrasyon 5-Fold Cross-Validation MAE ve Ortalama ± Standart Sapma", fontweight="bold", fontsize=12.5)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, "fig1_MAE_comparison_dual_panel.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"\n7 adet 300 DPI lojistik tez grafigi kaydedildi: {plots_dir}/")
