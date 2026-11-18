import argparse
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import swintransformerv2 as sv2
from configs import data_config, train_config
from datasets import DFGCFrameDataset, TransformSubset, build_transform


def build_network(image_size):
    if isinstance(image_size, (list, tuple)):
        image_size = int(image_size[0])
    return sv2.SwinTransformerV2(
        image_size=image_size,
        in_channels=3,
        num_classes=1,
        window_size=16,
        embed_dim=192,
        depths=[2, 2, 18, 2],
        num_heads=[6, 12, 24, 48],
    )


@torch.no_grad()
def get_frame_predictions(network, loader, device):
    network.eval()
    y_true, y_pred = [], []
    for imgs, mos in loader:
        imgs = imgs.to(device, non_blocking=True)
        preds = network(imgs).detach().float().cpu().view(-1).numpy()
        targets = mos.view(-1).float().cpu().numpy()
        y_pred.extend(preds.tolist())
        y_true.extend(targets.tolist())
    return np.array(y_true, dtype=np.float64), np.array(y_pred, dtype=np.float64)


def calc_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "PLCC": float(pearsonr(y_true, y_pred)[0]) if len(y_true) > 1 else 0.0,
        "SRCC": float(spearmanr(y_true, y_pred)[0]) if len(y_true) > 1 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(parents=[train_config.build_parser(), data_config.build_parser()])
    parser.add_argument("--out_dir", type=str, default="./pred/test_calibrated_results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    network = build_network(args.image_size).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    state = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
    clean_state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    network.load_state_dict(clean_state, strict=False)
    print(f"Model yuklendi: {args.ckpt}")

    val_transform = build_transform(input_size=args.image_size, aug="test")

    # 1. Kalibrasyon parametrelerini (a, b) egitim kumesinden ogren
    train_ds = DFGCFrameDataset(
        root_dir=args.root_dir,
        label_file="label/train_set.csv",
        crop_file=args.crop_file,
        crop_ratio=args.crop_ratio,
        sample=args.sample,
        aug="test",
    )
    train_ds = TransformSubset(train_ds, val_transform)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    tr_true, tr_pred = get_frame_predictions(network, train_loader, device)

    a, b = np.polyfit(tr_pred, tr_true, deg=1)
    print(f"Egitim Kumesinden Ogrenilen Kalibrasyon: y = {a:.6f} * x + ({b:.6f})\n")

    phases = [1, 2, 3]
    results = {}

    for phase in phases:
        test_label = f"label/test_set{phase}.csv"
        test_ds = DFGCFrameDataset(
            root_dir=args.root_dir,
            label_file=test_label,
            crop_file=args.crop_file,
            crop_ratio=args.crop_ratio,
            sample=args.sample,
            aug="test",
        )
        test_ds = TransformSubset(test_ds, val_transform)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
        te_true, te_raw = get_frame_predictions(network, test_loader, device)
        te_cal = np.clip(a * te_raw + b, 1.0, 5.0)

        results[phase] = {
            "y_true": te_true,
            "y_raw": te_raw,
            "y_cal": te_cal,
            "raw": calc_metrics(te_true, te_raw),
            "cal": calc_metrics(te_true, te_cal),
        }

    # 2. Yan Yana Karsilastirmali Ozet Tablo Olustur
    metrics_order = ["MAE", "MSE", "R2", "PLCC", "SRCC"]
    lines = [
        "=========================================================================================",
        f"TUM TEST FAZLARI (PHASE 1, 2, 3) YAN YANA KARSILASTIRMA RAPORU",
        f"Model: {args.ckpt}",
        f"Kalibrasyon Formulu (Train Set Uzerinden): y_cal = {a:.6f} * y_raw + ({b:.6f})",
        "=========================================================================================\n",
        "--- BOLUM 1: HAM TAHMIN SONUCLARI (RAW OUTPUT) ---",
        f"{'Metrik':<10} | {'Test Phase 1':<14} | {'Test Phase 2':<14} | {'Test Phase 3':<14} | {'Ortalama (Mean)':<15}",
        "-" * 78,
    ]

    for m in metrics_order:
        v1, v2, v3 = results[1]["raw"][m], results[2]["raw"][m], results[3]["raw"][m]
        mean_v = np.mean([v1, v2, v3])
        lines.append(f"{m:<10} | {v1:<14.6f} | {v2:<14.6f} | {v3:<14.6f} | {mean_v:<15.6f}")

    lines.extend([
        "\n--- BOLUM 2: KALIBRE EDILMIS SONUCLAR (CALIBRATED 1-5 MOS) ---",
        f"{'Metrik':<10} | {'Test Phase 1':<14} | {'Test Phase 2':<14} | {'Test Phase 3':<14} | {'Ortalama (Mean)':<15}",
        "-" * 78,
    ])

    for m in metrics_order:
        v1, v2, v3 = results[1]["cal"][m], results[2]["cal"][m], results[3]["cal"][m]
        mean_v = np.mean([v1, v2, v3])
        lines.append(f"{m:<10} | {v1:<14.6f} | {v2:<14.6f} | {v3:<14.6f} | {mean_v:<15.6f}")

    lines.append("=========================================================================================")
    report_text = "\n".join(lines)
    print(report_text)

    summary_path = os.path.join(args.out_dir, "all_test_phases_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")
    print(f"\nOzet tablo kaydedildi: {summary_path}")

    # 3. 3 Test Fazini Yan Yana Gosteren Kalibre Edilmis Regresyon Scatter Grafigi
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), dpi=300)
    colors = {1: "#1F77B4", 2: "#2CA02C", 3: "#9467BD"}

    for idx, phase in enumerate(phases):
        ax = axes[idx]
        y_true = results[phase]["y_true"]
        y_cal = results[phase]["y_cal"]
        m_dict = results[phase]["cal"]

        ax.scatter(y_true, y_cal, alpha=0.35, s=18, color=colors[phase], edgecolors="none", label="Test Örnekleri")
        ax.plot([1.0, 5.0], [1.0, 5.0], color="#222222", linestyle="--", linewidth=1.4, label="İdeal Doğru (y = x)")

        slope, intercept = np.polyfit(y_true, y_cal, 1)
        x_vals = np.linspace(1.0, 5.0, 100)
        ax.plot(x_vals, slope * x_vals + intercept, color="#FF8C00", linewidth=1.6, label=f"Eğilim (y={slope:.2f}x+{intercept:.2f})")

        stats_box = (
            f"MAE  : {m_dict['MAE']:.4f}\n"
            f"MSE  : {m_dict['MSE']:.4f}\n"
            f"R²   : {m_dict['R2']:.4f}\n"
            f"PLCC : {m_dict['PLCC']:.4f}\n"
            f"SRCC : {m_dict['SRCC']:.4f}"
        )
        ax.text(
            0.04, 0.96, stats_box, transform=ax.transAxes, fontsize=9.5, va="top", family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CCCCCC", alpha=0.92)
        )

        ax.set_xlim(0.8, 5.2)
        ax.set_ylim(0.8, 5.2)
        ax.set_xlabel("Gerçek MOS Puanı (Ground Truth)", fontweight="bold")
        if idx == 0:
            ax.set_ylabel("Kalibre Edilmiş Tahmin (Predicted MOS)", fontweight="bold")
        ax.set_title(f"Test Fazı {phase} (test_set{phase})", fontweight="bold", pad=12)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=8.5)

    plt.suptitle("DFGC2022 Test Setleri (Phase 1, 2, 3) — Yan Yana Regresyon Performansı (Kalibre Edilmiş 1–5 MOS)", fontweight="bold", fontsize=13, y=1.02)
    plt.tight_layout()
    fig_path = os.path.join(args.out_dir, "all_test_phases_scatter.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Yan yana 3 fazli grafik kaydedildi: {fig_path}")


if __name__ == "__main__":
    main()
