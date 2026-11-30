import argparse
import os
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import swintransformerv2 as sv2
from configs import data_config, train_config
from datasets import DFGCFrameDataset, DFGCFrameTestDataset, TransformSubset, build_transform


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
def get_train_predictions(network, loader, device):
    network.eval()
    y_true, y_pred = [], []
    for imgs, mos in loader:
        imgs = imgs.to(device, non_blocking=True)
        preds = network(imgs).detach().float().cpu().view(-1).numpy()
        targets = mos.view(-1).float().cpu().numpy()
        y_pred.extend(preds.tolist())
        y_true.extend(targets.tolist())
    return np.array(y_true, dtype=np.float64), np.array(y_pred, dtype=np.float64)


@torch.no_grad()
def get_video_test_predictions(network, loader, csv_path, device):
    network.eval()
    vid_scores = {}
    for imgs, paths in loader:
        imgs = imgs.to(device, non_blocking=True)
        preds = network(imgs).detach().float().cpu().view(-1).numpy()
        for p, score in zip(paths, preds):
            rel = p.replace("\\", "/")
            vid_key = os.path.dirname(rel) + ".mp4"
            vid_scores.setdefault(vid_key, []).append(float(score))

    df = pd.read_csv(csv_path)
    y_true, y_pred = [], []
    for _, row in df.iterrows():
        fname = str(row["file"]).strip()
        if fname in vid_scores:
            y_true.append(float(row["mos"]))
            y_pred.append(float(np.mean(vid_scores[fname])))
    return np.array(y_true, dtype=np.float64), np.array(y_pred, dtype=np.float64)


def calc_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "PLCC": float(pearsonr(y_true, y_pred)[0]),
        "SRCC": float(spearmanr(y_true, y_pred)[0]),
    }


def evaluate_mode(network, args, a, b, use_crop, device):
    mode_tag = "with_crop" if use_crop else "without_crop"
    mode_title = "Yüz Kırpma Koordinatları Kullanılarak (With Crop File)" if use_crop else "Yüz Kırpma Kullanılmadan (Without Crop File)"
    aug_name = "group1_test" if use_crop else "test"
    tf = build_transform(input_size=args.image_size, aug=aug_name)

    def test_collate(batch):
        return torch.stack([it[0] for it in batch], dim=0), [it[1] for it in batch]

    phases = [1, 2, 3]
    results = {}
    for phase in phases:
        crop_csv = f"./crop/test_set{phase}_crop_frame.csv" if use_crop else None
        test_gen = DFGCFrameTestDataset(args.root_dir, f"label/test_set{phase}.txt", crop_csv, crop_ratio=args.crop_ratio, sample=args.sample)
        test_loader = DataLoader(TransformSubset(test_gen, tf, with_path=True), batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=test_collate)
        te_true, te_raw = get_video_test_predictions(network, test_loader, f"label/test_set{phase}.csv", device)
        te_cal = np.clip(a * te_raw + b, 1.0, 5.0)
        results[phase] = {
            "y_true": te_true, "y_raw": te_raw, "y_cal": te_cal,
            "raw": calc_metrics(te_true, te_raw),
            "cal": calc_metrics(te_true, te_cal),
        }

    lines = [
        f"\n=========================================================================================",
        f"TEST SONUCLARI: {mode_title}",
        f"Kalibrasyon Formulu: y_cal = {a:.6f} * y_raw + ({b:.6f})",
        f"=========================================================================================",
    ]
    for tag, key in [("HAM TAHMIN (RAW)", "raw"), ("KALIBRE EDILMIS (1-5 MOS)", "cal")]:
        lines.append(f"\n--- {tag} ---")
        lines.append(f"{'Metrik':<8} | {'Phase 1':<12} | {'Phase 2':<12} | {'Phase 3':<12} | {'Ortalama':<12}")
        for m in ["MAE", "MSE", "R2", "PLCC", "SRCC"]:
            v1, v2, v3 = results[1][key][m], results[2][key][m], results[3][key][m]
            lines.append(f"{m:<8} | {v1:<12.6f} | {v2:<12.6f} | {v3:<12.6f} | {np.mean([v1, v2, v3]):<12.6f}")

    report = "\n".join(lines)
    print(report)
    with open(os.path.join(args.out_dir, f"summary_{mode_tag}.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), dpi=300)
    colors = {1: "#1F77B4", 2: "#2CA02C", 3: "#9467BD"} if use_crop else {1: "#D9534F", 2: "#E67E22", 3: "#8E44AD"}
    for idx, phase in enumerate(phases):
        ax = axes[idx]
        yt, yc, md = results[phase]["y_true"], results[phase]["y_cal"], results[phase]["cal"]
        ax.scatter(yt, yc, alpha=0.45, s=24, color=colors[phase], edgecolors="black", linewidth=0.3, label="Test Videoları")
        ax.plot([1.0, 5.0], [1.0, 5.0], color="#222222", linestyle="--", linewidth=1.4, label="İdeal Doğru (y = x)")
        sl, ic = np.polyfit(yt, yc, 1)
        xs = np.linspace(1.0, 5.0, 100)
        ax.plot(xs, sl * xs + ic, color="#FF8C00", linewidth=1.6, label=f"Eğilim (y={sl:.2f}x+{ic:.2f})")
        stats_box = f"MAE  : {md['MAE']:.4f}\nMSE  : {md['MSE']:.4f}\nR²   : {md['R2']:.4f}\nPLCC : {md['PLCC']:.4f}\nSRCC : {md['SRCC']:.4f}"
        ax.text(0.04, 0.96, stats_box, transform=ax.transAxes, fontsize=9.5, va="top", family="monospace",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CCCCCC", alpha=0.92))
        ax.set_xlim(0.8, 5.2); ax.set_ylim(0.8, 5.2); ax.set_xlabel("Gerçek Video MOS", fontweight="bold")
        if idx == 0:
            ax.set_ylabel("Kalibre Tahmin MOS", fontweight="bold")
        ax.set_title(f"Test Fazı {phase}", fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4); ax.legend(loc="lower right", fontsize=8.5)

    plt.suptitle(f"DFGC2022 Test Setleri (Phase 1, 2, 3) — {mode_title}", fontweight="bold", fontsize=12.5, y=1.02)
    plt.tight_layout()
    fig_path = os.path.join(args.out_dir, f"scatter_{mode_tag}.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Grafik kaydedildi: {fig_path}")


def main():
    parser = argparse.ArgumentParser(parents=[train_config.build_parser(), data_config.build_parser()])
    parser.add_argument("--out_dir", type=str, default="./pred/linear_calibration_test_results")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    network = build_network(args.image_size).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    state = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
    network.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in state.items()}, strict=False)
    print(f"Model yuklendi: {args.ckpt}")

    train_tf = build_transform(input_size=args.image_size, aug="group1_test")
    train_ds = TransformSubset(DFGCFrameDataset(root_dir=args.root_dir, label_file="label/train_set.csv", crop_file=args.crop_file, crop_ratio=args.crop_ratio, sample=args.sample, aug="group1_test"), train_tf)
    tr_true, tr_pred = get_train_predictions(network, DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=4), device)
    a, b = np.polyfit(tr_pred, tr_true, deg=1)

    evaluate_mode(network, args, a, b, use_crop=True, device=device)
    evaluate_mode(network, args, a, b, use_crop=False, device=device)


if __name__ == "__main__":
    main()
