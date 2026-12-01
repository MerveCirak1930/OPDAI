import os, re, random
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from train_opdai_optimized import (
    set_seed, build_video_entries, VideoEvalDataset, build_network,
    predict_video_eval, predict_test_set, fit_logistic, logistic_5param, calc_metrics
)
from datasets import build_transform, DFGCFrameTestDataset, TransformSubset


def plot_training_curves(log_path, out_png):
    epochs, losses, plccs, srccs, s_vals = [], [], [], [], []
    pat = re.compile(
        r"Epoch\s+(\d+)/\d+\s+\|\s+Loss:\s+([\d.]+)\s+\|\s+"
        r"Val PLCC:\s+([-\d.]+)\s+\|\s+Val SRCC:\s+([-\d.]+)\s+\|\s+Val S:\s+([-\d.]+)"
    )
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            m = pat.search(line)
            if m:
                epochs.append(int(m.group(1)))
                losses.append(float(m.group(2)))
                plccs.append(float(m.group(3)))
                srccs.append(float(m.group(4)))
                s_vals.append(float(m.group(5)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)
    ax1.plot(epochs, losses, color="#D9534F", linewidth=1.8, label="Egitim Kaybi")
    ax1.set_title("OPDAI Makale Optimizasyonu — Egitim Kaybi", fontweight="bold")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.4); ax1.legend()

    ax2.plot(epochs, plccs, color="#1F77B4", linewidth=1.5, label="Val PLCC")
    ax2.plot(epochs, srccs, color="#2CA02C", linewidth=1.5, label="Val SRCC")
    ax2.plot(epochs, s_vals, color="#9467BD", linewidth=2.0, label="Val Final Skor (S)")
    bi = int(np.argmax(s_vals))
    ax2.scatter([epochs[bi]], [s_vals[bi]], color="black", zorder=5,
                label=f"En Iyi (Ep {epochs[bi]}: {s_vals[bi]:.4f})")
    ax2.set_title("Video-Duzeyi Dogrulama Korelasyonu", fontweight="bold")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Skor")
    ax2.grid(True, linestyle="--", alpha=0.4); ax2.legend()
    plt.tight_layout(); plt.savefig(out_png, dpi=300); plt.close(fig)


def plot_scatter_grid(results, title_prefix, out_png, is_crop=True):
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), dpi=300)
    cols = {1: "#1F77B4", 2: "#2CA02C", 3: "#9467BD"} if is_crop else {1: "#D9534F", 2: "#E67E22", 3: "#8E44AD"}
    for idx, phase in enumerate((1, 2, 3)):
        ax = axes[idx]
        yt, yc, md = results[phase]["y_true"], results[phase]["y_cal"], results[phase]["metrics"]
        ax.scatter(yt, yc, alpha=0.45, s=24, color=cols[phase], edgecolors="black", linewidth=0.3, label="Test Videolari")
        ax.plot([1.0, 5.0], [1.0, 5.0], color="#222222", linestyle="--", linewidth=1.4, label="Ideal Dogru (y = x)")
        sl, ic = np.polyfit(yt, yc, 1)
        xs = np.linspace(1.0, 5.0, 100)
        ax.plot(xs, sl * xs + ic, color="#FF8C00", linewidth=1.6, label=f"Egilim (y={sl:.2f}x+{ic:.2f})")
        sv = 0.5 * (md["PLCC"] + md["SRCC"])
        box = f"MAE  : {md['MAE']:.4f}\nMSE  : {md['MSE']:.4f}\nR2   : {md['R2']:.4f}\nPLCC : {md['PLCC']:.4f}\nSRCC : {md['SRCC']:.4f}\nS    : {sv:.4f}"
        ax.text(0.04, 0.96, box, transform=ax.transAxes, fontsize=9.2, va="top", family="monospace",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CCCCCC", alpha=0.92))
        ax.set_xlim(0.8, 5.2); ax.set_ylim(0.8, 5.2); ax.set_xlabel("Gercek Video MOS", fontweight="bold")
        if idx == 0:
            ax.set_ylabel("Kalibre Tahmin MOS", fontweight="bold")
        ax.set_title(f"{title_prefix} — Phase {phase}", fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35); ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout(); plt.savefig(out_png, dpi=300); plt.close(fig)


def plot_tta_comparison(tta_data, out_png):
    labels = ["Phase 1", "Phase 2", "Phase 3", "Genel Final (S)"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), dpi=300)
    for ax, (ck, ct) in zip(axes, (("LIN", "Lineer Kalibrasyon"), ("LOG", "5-Parametreli Lojistik Kalibrasyon"))):
        bv = [0.5 * (tta_data["BEFORE"][ck][p]["PLCC"] + tta_data["BEFORE"][ck][p]["SRCC"]) for p in (1, 2, 3)]
        av = [0.5 * (tta_data["AFTER"][ck][p]["PLCC"] + tta_data["AFTER"][ck][p]["SRCC"]) for p in (1, 2, 3)]
        bv.append(float(np.mean(bv))); av.append(float(np.mean(av)))
        x = np.arange(len(labels)); w = 0.35
        r1 = ax.bar(x - w / 2, bv, w, label="TTA Oncesi (10 Kare)", color="#7F8C8D", edgecolor="black", linewidth=0.5)
        r2 = ax.bar(x + w / 2, av, w, label="TTA Sonrasi (3 Kare + H-Flip TTA)", color="#2980B9", edgecolor="black", linewidth=0.5)
        for rect in list(r1) + list(r2):
            h = rect.get_height()
            ax.annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        ax.set_ylim(0.70, 0.98); ax.set_xticks(x); ax.set_xticklabels(labels, fontweight="bold")
        ax.set_ylabel("Final Skor (S)", fontweight="bold"); ax.set_title(ct, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4); ax.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(out_png, dpi=300); plt.close(fig)


def main():
    set_seed(42)
    root_dir = "/mnt/data_storage/commons/Merve/DFGC2022_Dataset"
    for d in ("pred/opdai_opt_plots", "pred/opdai_opt_linear_test_results", "pred/opdai_opt_logistic_test_results", "pred/opdai_opt_tta_comparison"):
        os.makedirs(d, exist_ok=True)

    plot_training_curves("./weights/opdai_optimized/train_opdai_opt.log", "pred/opdai_opt_plots/training_curves.png")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_network((256, 256)).to(device)
    ckpt = torch.load("./weights/opdai_optimized/sota_opdai_opt.pth", map_location=device, weights_only=False)
    net.load_state_dict(ckpt["state_dict"])
    if torch.cuda.device_count() > 1:
        net = nn.DataParallel(net)

    clean_tf = build_transform(input_size=(256, 256), aug="test")
    all_videos = build_video_entries(root_dir, "label/train_set.csv", "./crop/train_crop_frame.csv")
    random.Random(42).shuffle(all_videos)
    tr_ld = DataLoader(VideoEvalDataset(all_videos[:600], clean_tf, 1.3), batch_size=32, shuffle=False, num_workers=4)
    yt_tr, yp_tr = predict_video_eval(net, tr_ld, device, use_tta=True)
    a, b = np.polyfit(yp_tr, yt_tr, deg=1); popt = fit_logistic(yp_tr, yt_tr)

    def test_collate(batch):
        return torch.stack([next(iter(it)) for it in batch], dim=0), [tuple(it)[-1] for it in batch]

    for use_crop in (True, False):
        tag = "with_crop" if use_crop else "without_crop"
        t_str = "With Crop (3 Kare + TTA)" if use_crop else "Without Crop (3 Kare + TTA)"
        r_lin, r_log = {}, {}
        for phase in (1, 2, 3):
            c_csv = f"./crop/test_set{phase}_crop_frame.csv" if use_crop else None
            gen = DFGCFrameTestDataset(root_dir, f"label/test_set{phase}.txt", c_csv, 1.3, [0.25, 0.50, 0.75])
            ld = DataLoader(TransformSubset(gen, clean_tf, with_path=True), batch_size=32, shuffle=False, num_workers=4, collate_fn=test_collate)
            yt, yr = predict_test_set(net, ld, f"label/test_set{phase}.csv", device, use_tta=True)
            yc_lin, yc_log = np.clip(a * yr + b, 1.0, 5.0), np.clip(logistic_5param(yr, *popt), 1.0, 5.0)
            r_lin[phase] = {"y_true": yt, "y_cal": yc_lin, "metrics": calc_metrics(yt, yc_lin)}
            r_log[phase] = {"y_true": yt, "y_cal": yc_log, "metrics": calc_metrics(yt, yc_log)}
        plot_scatter_grid(r_lin, f"Lineer ({t_str})", f"pred/opdai_opt_linear_test_results/scatter_{tag}.png", use_crop)
        plot_scatter_grid(r_log, f"Lojistik ({t_str})", f"pred/opdai_opt_logistic_test_results/scatter_{tag}.png", use_crop)
        for fld, rd in (("pred/opdai_opt_linear_test_results", r_lin), ("pred/opdai_opt_logistic_test_results", r_log)):
            sa = sum(rd[p]["metrics"]["PLCC"] + rd[p]["metrics"]["SRCC"] for p in (1, 2, 3)) / 6.0
            with open(f"{fld}/summary_{tag}.txt", "w", encoding="utf-8") as f:
                f.write(f"OPDAI MAKALE OPTIMIZASYONU ({t_str}) — FINAL SKOR S: {sa:.6f}\n" + "=" * 75 + "\n")
                for p in (1, 2, 3):
                    m = rd[p]["metrics"]
                    f.write(f"Phase {p}: MAE={m['MAE']:.4f} | MSE={m['MSE']:.4f} | R2={m['R2']:.4f} | PLCC={m['PLCC']:.4f} | SRCC={m['SRCC']:.4f}\n")

    tta_data = {"BEFORE": {"LIN": {}, "LOG": {}}, "AFTER": {"LIN": {}, "LOG": {}}}
    for tk, sc, tf_flag in (("BEFORE", 10, False), ("AFTER", [0.25, 0.50, 0.75], True)):
        for phase in (1, 2, 3):
            gen = DFGCFrameTestDataset(root_dir, f"label/test_set{phase}.txt", f"./crop/test_set{phase}_crop_frame.csv", 1.3, sc)
            ld = DataLoader(TransformSubset(gen, clean_tf, with_path=True), batch_size=32, shuffle=False, num_workers=4, collate_fn=test_collate)
            yt, yr = predict_test_set(net, ld, f"label/test_set{phase}.csv", device, use_tta=tf_flag)
            tta_data[tk]["LIN"][phase] = calc_metrics(yt, np.clip(a * yr + b, 1.0, 5.0))
            tta_data[tk]["LOG"][phase] = calc_metrics(yt, np.clip(logistic_5param(yr, *popt), 1.0, 5.0))
    plot_tta_comparison(tta_data, "pred/opdai_opt_tta_comparison/tta_before_after_comparison.png")
    print("Adim 4 gorselleri basariyla olusturuldu!")


if __name__ == "__main__":
    main()
