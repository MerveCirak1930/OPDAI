import argparse, os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from scipy.optimize import curve_fit
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import swintransformerv2 as sv2
from configs import data_config, train_config
from datasets import DFGCFrameDataset, DFGCFrameTestDataset, TransformSubset, build_transform

def logistic_5param(x, b1, b2, b3, b4, b5):
    z = np.clip(b2 * (x - b3), -60.0, 60.0)
    return b1 * (0.5 - 1.0 / (1.0 + np.exp(z))) + b4 * x + b5

def fit_logistic(y_pred, y_true):
    p0 = [float(np.max(y_true) - np.min(y_true)), 1.0 / (float(np.std(y_pred)) + 1e-6), float(np.mean(y_pred)), 0.05, float(np.mean(y_true))]
    try:
        popt, _ = curve_fit(logistic_5param, y_pred, y_true, p0=p0, maxfev=20000)
        return popt
    except Exception:
        a, b = np.polyfit(y_pred, y_true, deg=1)
        return np.array([0.0, 1.0, 0.0, a, b])

def build_network(image_size):
    if isinstance(image_size, (list, tuple)):
        image_size = int(next(iter(image_size)))
    return sv2.SwinTransformerV2(image_size=image_size, in_channels=3, num_classes=1, window_size=16, embed_dim=192, depths=(2, 2, 18, 2), num_heads=(6, 12, 24, 48))

def load_models(ckpt_paths, image_size, device):
    models = []
    for p in ckpt_paths:
        net = build_network(image_size).to(device)
        ckpt = torch.load(p, map_location=device, weights_only=False)
        state = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
        net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in state.items()}, strict=False)
        net.eval()
        models.append(net)
    return models

@torch.no_grad()
def forward_batch(models, imgs, use_tta=False):
    imgs = imgs.to(next(models[0].parameters()).device, non_blocking=True)
    p1 = np.mean([m(imgs).detach().float().cpu().view(-1).numpy() for m in models], axis=0)
    if not use_tta:
        return p1
    imgs_flip = torch.flip(imgs, dims=[3])
    p2 = np.mean([m(imgs_flip).detach().float().cpu().view(-1).numpy() for m in models], axis=0)
    return 0.5 * (p1 + p2)

@torch.no_grad()
def get_train_preds(models, loader):
    y_true, y_pred = [], []
    for imgs, mos in loader:
        preds = forward_batch(models, imgs, use_tta=False)
        y_pred.extend(preds.tolist())
        y_true.extend(mos.view(-1).float().cpu().numpy().tolist())
    return np.array(y_true, dtype=np.float64), np.array(y_pred, dtype=np.float64)

@torch.no_grad()
def eval_test_phase(models, loader, csv_path, use_tta=False):
    vid_scores = {}
    for imgs, paths in loader:
        preds = forward_batch(models, imgs, use_tta=use_tta)
        for p, sc in zip(paths, preds):
            vid_scores.setdefault(os.path.dirname(p.replace("\\", "/")) + ".mp4", []).append(float(sc))
    df = pd.read_csv(csv_path)
    y_true, y_pred = [], []
    for _, row in df.iterrows():
        fname = str(row["file"]).strip()
        if fname in vid_scores:
            y_true.append(float(row["mos"]))
            y_pred.append(float(np.mean(vid_scores[fname])))
    return np.array(y_true, dtype=np.float64), np.array(y_pred, dtype=np.float64)

def calc_metrics(yt, yp):
    return {
        "MAE": float(mean_absolute_error(yt, yp)),
        "MSE": float(mean_squared_error(yt, yp)),
        "R2": float(r2_score(yt, yp)),
        "PLCC": float(next(iter(pearsonr(yt, yp)))),
        "SRCC": float(next(iter(spearmanr(yt, yp)))),
    }

def main():
    parser = argparse.ArgumentParser(parents=[train_config.build_parser(), data_config.build_parser()])
    parser.add_argument("--mode", type=str, default="single", choices=["single", "linear_ensemble", "logistic_ensemble"])
    parser.add_argument("--out_dir", type=str, default="./pred/inference_ablation_results")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mode == "single":
        ckpts = [args.ckpt]
        cal_type = "linear"
    elif args.mode == "linear_ensemble":
        ckpts = [f"./weights/kfold_5/fold_{i}_best.pth" for i in range(1, 6)]
        cal_type = "linear"
    else:
        ckpts = [f"./weights/kfold_5_logistic/fold_{i}_best.pth" for i in range(1, 6)]
        cal_type = "logistic"

    models = load_models(ckpts, args.image_size, device)
    tf = build_transform(input_size=args.image_size, aug="test")

    tr_ds = TransformSubset(DFGCFrameDataset(args.root_dir, "label/train_set.csv", args.crop_file, args.crop_ratio, 10, "test"), tf)
    tr_true, tr_pred = get_train_preds(models, DataLoader(tr_ds, batch_size=args.batch_size, shuffle=False, num_workers=4))
    a, b = np.polyfit(tr_pred, tr_true, deg=1)
    popt = fit_logistic(tr_pred, tr_true)

    def calibrate(y_raw):
        if cal_type == "linear":
            return np.clip(a * y_raw + b, 1.0, 5.0)
        return np.clip(logistic_5param(y_raw, *popt), 1.0, 5.0)

    def test_collate(batch):
        return torch.stack([next(iter(it)) for it in batch], dim=0), [tuple(it)[-1] for it in batch]

    configs = [
        ("1) Baseline (10 Kare, TTA Yok)", 10, False),
        ("2) Sadece 3 Kare ([0.25, 0.5, 0.75], TTA Yok)", [0.25, 0.5, 0.75], False),
        ("3) Sadece TTA (10 Kare + H-Flip TTA)", 10, True),
        ("4) 3 Kare + TTA (OPDAI Tam Protokol)", [0.25, 0.5, 0.75], True),
    ]

    summary_rows = []
    lines = ["=" * 95, f"CIKARIM (INFERENCE) ABLASYON ANALIZI — MODEL MODU: {args.mode.upper()} ({cal_type.upper()})", "=" * 95]

    for cfg_name, sample_cfg, use_tta in configs:
        phase_metrics = {}
        for phase in (1, 2, 3):
            gen = DFGCFrameTestDataset(args.root_dir, f"label/test_set{phase}.txt", f"./crop/test_set{phase}_crop_frame.csv", args.crop_ratio, sample_cfg)
            loader = DataLoader(TransformSubset(gen, tf, with_path=True), batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=test_collate)
            yt, yr = eval_test_phase(models, loader, f"label/test_set{phase}.csv", use_tta=use_tta)
            phase_metrics[phase] = calc_metrics(yt, calibrate(yr))

        mean_m = {m: float(np.mean([phase_metrics[p][m] for p in (1, 2, 3)])) for m in ("MAE", "MSE", "R2", "PLCC", "SRCC")}
        s_score = sum(phase_metrics[p]["PLCC"] + phase_metrics[p]["SRCC"] for p in (1, 2, 3)) / 6.0
        summary_rows.append((cfg_name, mean_m, s_score))

        lines.append(f"\n>>> {cfg_name}")
        lines.append(f"    Phase 1: PLCC={phase_metrics[1]['PLCC']:.4f}, SRCC={phase_metrics[1]['SRCC']:.4f}, MAE={phase_metrics[1]['MAE']:.4f}")
        lines.append(f"    Phase 2: PLCC={phase_metrics[2]['PLCC']:.4f}, SRCC={phase_metrics[2]['SRCC']:.4f}, MAE={phase_metrics[2]['MAE']:.4f}")
        lines.append(f"    Phase 3: PLCC={phase_metrics[3]['PLCC']:.4f}, SRCC={phase_metrics[3]['SRCC']:.4f}, MAE={phase_metrics[3]['MAE']:.4f}")
        lines.append(f"    ORTALAMA -> MAE: {mean_m['MAE']:.6f} | PLCC: {mean_m['PLCC']:.6f} | SRCC: {mean_m['SRCC']:.6f} | FINAL SKOR (S): {s_score:.6f}")

    base_s = summary_rows[0][2]
    lines.extend(["\n" + "=" * 95, f"{'Konfigürasyon':<46} | {'MAE ↓':<9} | {'PLCC ↑':<9} | {'SRCC ↑':<9} | {'Final S ↑':<10} | {'Fark (ΔS)':<9}", "-" * 95])
    for cfg_name, mm, sc in summary_rows:
        lines.append(f"{cfg_name:<46} | {mm['MAE']:<9.4f} | {mm['PLCC']:<9.4f} | {mm['SRCC']:<9.4f} | {sc:<10.6f} | {sc - base_s:+.6f}")

    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join(args.out_dir, f"ablation_{args.mode}.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=300)
    labels = ["1) Baseline\n(10 Kare)", "2) Sadece 3 Kare\n([0.25, 0.5, 0.75])", "3) Sadece TTA\n(10 Kare + Flip)", "4) 3 Kare + TTA\n(OPDAI Protokol)"]
    scores = [r[2] for r in summary_rows]
    colors = ["#7F8C8D", "#2E86C1", "#E67E22", "#16A085"]
    bars = ax.bar(labels, scores, color=colors, width=0.52, edgecolor="black")
    ax.set_ylim(min(scores) - 0.015, max(scores) + 0.015)
    ax.set_ylabel("Resmi Final Skor (S)", fontweight="bold")
    ax.set_title(f"Çıkarım (Inference) Ablasyon Analizi — {args.mode.upper()}", fontweight="bold", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, sc in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2.0, sc + 0.0012, f"{sc:.6f}\n({sc - base_s:+.4f})", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, f"ablation_{args.mode}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    main()
