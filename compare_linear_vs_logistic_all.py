import json
import os
import numpy as np
import matplotlib.pyplot as plt

lin_json = "./weights/kfold_5/kfold_metrics.json"
log_json = "./weights/kfold_5_logistic/kfold_metrics.json"
out_dir = "./pred/linear_vs_logistic_comparison"
os.makedirs(out_dir, exist_ok=True)

with open(lin_json, "r", encoding="utf-8") as f:
    d_lin = json.load(f)["folds"]
with open(log_json, "r", encoding="utf-8") as f:
    d_log = json.load(f)["folds"]

metrics = ("MAE", "MSE", "R2", "PLCC", "SRCC")
lines = [
    "===============================================================================================",
    "5-FOLD CROSS-VALIDATION: LINEER VS. 5-PARAMETRELI LOJISTIK KALIBRASYON KARSILASTIRMASI",
    "===============================================================================================",
    f"{'Metrik':<8} | {'Lineer (Mean +- Std)':<24} | {'Lojistik (Mean +- Std)':<24} | {'Fark (Mean)':<12}",
    "-----------------------------------------------------------------------------------------------",
]

lin_map, log_map = {}, {}
for m in metrics:
    v_lin = tuple(x["cal"][m] for x in d_lin)
    v_log = tuple(x["cal"][m] for x in d_log)
    m1, s1 = float(np.mean(v_lin)), float(np.std(v_lin))
    m2, s2 = float(np.mean(v_log)), float(np.std(v_log))
    lin_map[m] = m1
    log_map[m] = m2
    lines.append(f"{m:<8} | {m1:.6f} +- {s1:.6f}   | {m2:.6f} +- {s2:.6f}   | {m2 - m1:+.6f}")

report = "\n".join(lines)
print("\n" + report)
with open(os.path.join(out_dir, "kfold_linear_vs_logistic.txt"), "w", encoding="utf-8") as f:
    f.write(report + "\n")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
x1 = np.arange(2)
ax1.bar(x1 - 0.17, (lin_map["MAE"], lin_map["MSE"]), width=0.34, label="Lineer Kalibrasyon", color="#2E86C1", edgecolor="black")
ax1.bar(x1 + 0.17, (log_map["MAE"], log_map["MSE"]), width=0.34, label="Lojistik Kalibrasyon (5P)", color="#16A085", edgecolor="black")
ax1.set_xticks(x1); ax1.set_xticklabels(("MAE ↓", "MSE ↓"), fontweight="bold")
ax1.set_title("Hata Metrikleri (Düşük Daha İyi)", fontweight="bold")
ax1.grid(axis="y", linestyle="--", alpha=0.4); ax1.legend()

x2 = np.arange(3)
ax2.bar(x2 - 0.17, (lin_map["R2"], lin_map["PLCC"], lin_map["SRCC"]), width=0.34, label="Lineer Kalibrasyon", color="#2E86C1", edgecolor="black")
ax2.bar(x2 + 0.17, (log_map["R2"], log_map["PLCC"], log_map["SRCC"]), width=0.34, label="Lojistik Kalibrasyon (5P)", color="#16A085", edgecolor="black")
ax2.set_ylim(0.95, 1.005)
ax2.set_xticks(x2); ax2.set_xticklabels(("R² ↑", "PLCC ↑", "SRCC ↑"), fontweight="bold")
ax2.set_title("Korelasyon ve Açıklayıcılık (Yüksek Daha İyi)", fontweight="bold")
ax2.grid(axis="y", linestyle="--", alpha=0.4); ax2.legend()

plt.suptitle("5-Fold Cross-Validation: Lineer vs. Lojistik Kalibrasyon Karşılaştırması", fontweight="bold", fontsize=12.5)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "kfold_linear_vs_logistic.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Grafik kaydedildi: {out_dir}/kfold_linear_vs_logistic.png")
