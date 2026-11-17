
### 3. `plot_kfold_comparison.py` Dosyasının İçeriği (Kopyalayıp Yapıştırın)

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


METRIC_INFO = {
    "MAE": {"title": "Mean Absolute Error (MAE) — Ham vs Kalibre Edilmiş", "ylabel": "MAE (Düşük Daha İyi)"},
    "MSE": {"title": "Mean Squared Error (MSE) — Ham vs Kalibre Edilmiş", "ylabel": "MSE (Düşük Daha İyi)"},
    "R2": {"title": "Belirtme Katsayısı (R²) — Ham vs Kalibre Edilmiş", "ylabel": "R² Skoru (1.0'a Yakın Daha İyi)"},
    "PLCC": {"title": "Pearson Lineer Korelasyon Katsayısı (PLCC)", "ylabel": "PLCC (1.0'a Yakın Daha İyi)"},
    "SRCC": {"title": "Spearman Sıra Korelasyon Katsayısı (SRCC)", "ylabel": "SRCC (1.0'a Yakın Daha İyi)"},
}


def plot_metrics(json_path, out_dir):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    folds = data["folds"]
    fold_labels = [f"Fold {item['fold']}" for item in folds]
    x_pos = np.arange(len(folds))

    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#CCCCCC", "axes.linewidth": 0.8})

    for idx, (metric, info) in enumerate(METRIC_INFO.items(), start=1):
        raw_vals = np.array([item["raw"][metric] for item in folds], dtype=float)
        cal_vals = np.array([item["cal"][metric] for item in folds], dtype=float)

        raw_mean, raw_std = np.mean(raw_vals), np.std(raw_vals)
        cal_mean, cal_std = np.mean(cal_vals), np.std(cal_vals)

        fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=300)

        for i in range(len(folds)):
            ax.plot(
                [x_pos[i] - 0.12, x_pos[i] + 0.12],
                [raw_vals[i], cal_vals[i]],
                color="#888888",
                linestyle="--",
                linewidth=1.1,
                alpha=0.7,
                zorder=1,
            )

        ax.scatter(
            x_pos - 0.12,
            raw_vals,
            color="#D9534F",
            s=95,
            marker="o",
            edgecolors="black",
            linewidth=0.7,
            label=f"Ham Tahmin (Mean: {raw_mean:.4f} ± {raw_std:.4f})",
            zorder=3,
        )
        ax.scatter(
            x_pos + 0.12,
            cal_vals,
            color="#1F77B4",
            s=105,
            marker="s",
            edgecolors="black",
            linewidth=0.7,
            label=f"Kalibre Edilmiş (Mean: {cal_mean:.4f} ± {cal_std:.4f})",
            zorder=3,
        )

        ax.axhline(raw_mean, color="#D9534F", linestyle=":", linewidth=1.3, alpha=0.8)
        ax.axhline(cal_mean, color="#1F77B4", linestyle="-.", linewidth=1.3, alpha=0.8)

        y_span = max(np.max(raw_vals) - np.min(cal_vals), 0.05)
        offset = y_span * 0.035
        for i in range(len(folds)):
            ax.text(x_pos[i] - 0.12, raw_vals[i] + offset, f"{raw_vals[i]:.4f}", ha="center", va="bottom", fontsize=8.5, color="#A94442")
            ax.text(x_pos[i] + 0.12, cal_vals[i] - offset, f"{cal_vals[i]:.4f}", ha="center", va="top", fontsize=8.5, color="#185A8A", fontweight="bold")

        ax.set_xticks(x_pos)
        ax.set_xticklabels(fold_labels, fontweight="bold")
        ax.set_ylabel(info["ylabel"], fontweight="bold")
        ax.set_title(info["title"], fontweight="bold", pad=14)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="best")

        plt.tight_layout()
        save_file = os.path.join(out_dir, f"fig{idx}_{metric}_comparison.png")
        plt.savefig(save_file, dpi=300)
        plt.close(fig)
        print(f"Kaydedildi: {save_file}")

    if "scatter" in data and data["scatter"]:
        all_true = np.concatenate([np.array(item["y_true"], dtype=float) for item in data["scatter"]])
        all_raw = np.concatenate([np.array(item["y_raw"], dtype=float) for item in data["scatter"]])
        all_cal = np.concatenate([np.array(item["y_cal"], dtype=float) for item in data["scatter"]])

        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=300)
        panels = [
            (axes[0], all_raw, "#D9534F", "Ham Tahmin (Raw Output)"),
            (axes[1], all_cal, "#1F77B4", "Kalibre Edilmiş Tahmin (1–5 MOS)"),
        ]

        for ax, preds, color, title in panels:
            mae = mean_absolute_error(all_true, preds)
            mse = mean_squared_error(all_true, preds)
            r2 = r2_score(all_true, preds)
            plcc = pearsonr(all_true, preds)[0][0]
            srcc = spearmanr(all_true, preds)[0][0]

            ax.scatter(all_true, preds, alpha=0.35, s=18, color=color, edgecolors="none", label="Doğrulama Örnekleri")
            ax.plot([1.0, 5.0], [1.0, 5.0], color="#222222", linestyle="--", linewidth=1.4, label="İdeal Doğru (y = x)")

            m, b = np.polyfit(all_true, preds, 1)
            x_line = np.linspace(1.0, 5.0, 100)
            ax.plot(x_line, m * x_line + b, color="#FF8C00", linewidth=1.6, label=f"Regresyon Eğilimi (y={m:.2f}x+{b:.2f})")

            stats_text = (
                f"MAE  : {mae:.4f}\n"
                f"MSE  : {mse:.4f}\n"
                f"R²   : {r2:.4f}\n"
                f"PLCC : {plcc:.4f}\n"
                f"SRCC : {srcc:.4f}"
            )
            ax.text(
                0.04, 0.96, stats_text,
                transform=ax.transAxes,
                fontsize=9.5,
                verticalalignment="top",
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
            )

            ax.set_xlim(0.8, 5.2)
            ax.set_xlabel("Gerçek MOS Puanı (Ground Truth)", fontweight="bold")
            ax.set_ylabel("Model Tahmini (Predicted MOS)", fontweight="bold")
            ax.set_title(title, fontweight="bold", pad=12)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=9)

        axes[1].set_ylim(0.8, 5.2)
        plt.suptitle("5-Fold Çapraz Doğrulama: Gerçek MOS vs. Tahmin Edilen MOS Dağılımı", fontweight="bold", fontsize=13, y=1.02)
        plt.tight_layout()
        scatter_file = os.path.join(out_dir, "fig6_MOS_regression_scatter.png")
        plt.savefig(scatter_file, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Kaydedildi: {scatter_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json_path", type=str, default="./weights/kfold_5/kfold_metrics.json")
    parser.add_argument("--out_dir", type=str, default="./weights/kfold_5/plots")
    args = parser.parse_args()
    plot_metrics(args.json_path, args.out_dir)