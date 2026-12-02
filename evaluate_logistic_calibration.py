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

def calc_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "PLCC": float(next(iter(pearsonr(y_true, y_pred)))),
        "SRCC": float(next(iter(spearmanr(y_true, y_pred)))),
    }

def build_network(image_size):
    if isinstance(image_size, (list, tuple)):
        image_size = int(next(iter(image_size)))
    return sv2.SwinTransformerV2(image_size=image_size, in_channels=3, num_classes=1, window_size=16, embed_dim=192, depths=(2, 2, 18, 2), num_heads=(6, 12, 24, 48))

@torch.no_grad()
def get_train_predictions(network, loader, device):
    network.eval()
    y_true, y_pred = [], []
    for imgs, mos in loader:
        preds = network(imgs.to(device, non_blocking=True)).detach().float().cpu().view(-1).numpy()
        y_pred.extend(preds.tolist())
        y_true.extend(mos.view(-1).float().cpu().numpy().tolist())
    return np.array(y_true, dtype=np.float64), np.array(y_pred, dtype=np.float64)

@torch.no_grad()
def get_video_test_predictions(network, loader, csv_path, device):
    network.eval()
    vid_scores = {}
    for imgs, paths in loader:
        preds = network(imgs.to(device, non_blocking=True)).detach().float().cpu().view(-1).numpy()
        for p, score in zip(paths, preds):
            vid_scores.setdefault(os.path.dirname(p.replace("\\", "/")) + ".mp4", []).append(float(score))
    df = pd.read_csv(csv_path)
    y_true, y_pred = [], []
    for _, row in df.iterrows():
        fname = str(row["file"]).strip()
        if fname in vid_scores:
            y_true.append(float(row["mos"]))
            y_pred.append(float(np.mean(vid_scores[fname])))
    return np.array(y_true, dtype=np.float64), np.array(y_pred, dtype=np.float64)

def run_mode(network, args, device, use_crop, out_dir):
    tag = "with_crop" if use_crop else "without_crop"
    title_tag = "Yüz Kırpma Koordinatları Kullanılarak (With Crop File)" if use_crop else "Yüz Kırpma Koordinatları Kullanılmadan (Without Crop File)"
    tf = build_transform(input_size=args.image_size, aug="group1_test")
    train_ds = TransformSubset(DFGCFrameDataset(args.root_dir, "label/train_set.csv", args.crop_file if use_crop else None, args.crop_ratio, args.sample, None), tf)
    tr_true, tr_pred = get_train_predictions(network, DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=4), device)
    popt = fit_logistic(tr_pred, tr_true)
    b1, b2, b3, b4, b5 = (float(v) for v in popt)

    def test_collate(batch):
        return torch.stack([next(iter(it)) for it in batch], dim=0), [tuple(it)[-1] for it in batch]

    phases = (1, 2, 3)
    raw_res, cal_res = {}, {}
    for phase in phases:
        gen = DFGCFrameTestDataset(args.root_dir, f"label/test_set{phase}.txt", f"./crop/test_set{phase}_crop_frame.csv" if use_crop else None, args.crop_ratio, args.sample)
        loader = DataLoader(TransformSubset(gen, tf, with_path=True), batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=test_collate)
        yt, yr = get_video_test_predictions(network, loader, f"label/test_set{phase}.csv", device)
        yc = np.clip(logistic_5param(yr, *popt), 1.0, 5.0)
        raw_res[phase] = {"yt": yt, "yp": yr, "m": calc_metrics(yt, yr)}
        cal_res[phase] = {"yt": yt, "yp": yc, "m": calc_metrics(yt, yc)}

    s_raw = sum(raw_res[p]["m"]["PLCC"] + raw_res[p]["m"]["SRCC"] for p in phases) / 6.0
    s_cal = sum(cal_res[p]["m"]["PLCC"] + cal_res[p]["m"]["SRCC"] for p in phases) / 6.0
    lines = ["=" * 89, f"LOJISTIK TEST SONUCLARI: {title_tag}", f"Lojistik Params: b1={b1:.6f}, b2={b2:.6f}, b3={b3:.6f}, b4={b4:.6f}, b5={b5:.6f}", "=" * 89]
    for sec, rd, sv in (("--- HAM TAHMIN (RAW) ---", raw_res, s_raw), ("--- LOJISTIK KALIBRE EDILMIS (1-5 MOS) ---", cal_res, s_cal)):
        lines.extend(["\n" + sec, f"{'Metrik':<8} | {'Phase 1':<12} | {'Phase 2':<12} | {'Phase 3':<12} | {'Ortalama':<12}"])
        for m in ("MAE", "MSE", "R2", "PLCC", "SRCC"):
            v1, v2, v3 = rd[1]["m"][m], rd[2]["m"][m], rd[3]["m"][m]
            lines.append(f"{m:<8} | {v1:<12.6f} | {v2:<12.6f} | {v3:<12.6f} | {np.mean((v1, v2, v3)):<12.6f}")
        lines.append(f"Final Skor (S = (PLCC1+SRCC1+PLCC2+SRCC2+PLCC3+SRCC3)/6) : {sv:.6f}")

    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join(out_dir, f"summary_{tag}.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), dpi=300)
    for idx, phase in enumerate(phases):
        ax = axes[idx]
        yt, yc, md = cal_res[phase]["yt"], cal_res[phase]["yp"], cal_res[phase]["m"]
        ax.scatter(yt, yc, alpha=0.45, s=24, color="#16A085", edgecolors="black", linewidth=0.3, label="Test Videoları (Lojistik)")
        ax.plot([1.0, 5.0], [1.0, 5.0], color="#222222", linestyle="--", linewidth=1.4, label="İdeal Doğru (y = x)")
        sl, ic = np.polyfit(yt, yc, 1); xs = np.linspace(1.0, 5.0, 100); ax.plot(xs, sl * xs + ic, color="#FF8C00", linewidth=1.6, label=f"Eğilim Doğrusu (y={sl:.2f}x+{ic:.2f})")
        ax.text(0.04, 0.96, f"MAE  : {md['MAE']:.4f}\nMSE  : {md['MSE']:.4f}\nR²   : {md['R2']:.4f}\nPLCC : {md['PLCC']:.4f}\nSRCC : {md['SRCC']:.4f}", transform=ax.transAxes, fontsize=9.5, va="top", family="monospace", bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CCCCCC", alpha=0.92))
        ax.set_xlim(0.8, 5.2); ax.set_ylim(0.8, 5.2); ax.set_xlabel("Gerçek Video MOS", fontweight="bold")
        if idx == 0: ax.set_ylabel("Lojistik Kalibre Tahmin MOS", fontweight="bold")
        ax.set_title(f"Test Fazı {phase} (Lojistik)", fontweight="bold"); ax.grid(True, linestyle="--", alpha=0.4); ax.legend(loc="lower right", fontsize=8.5)
    plt.suptitle(f"5-Parametreli Lojistik Kalibrasyon Test Sonuçları — {title_tag}", fontweight="bold", fontsize=12, y=1.02)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, f"scatter_{tag}.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

def main():
    parser = argparse.ArgumentParser(parents=[train_config.build_parser(), data_config.build_parser()])
    parser.add_argument("--out_dir", type=str, default="./pred/logistic_calibration_test_results")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_network(args.image_size).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    state = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
    net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in state.items()}, strict=False)
    run_mode(net, args, device, True, args.out_dir)
    run_mode(net, args, device, False, args.out_dir)

if __name__ == "__main__":
    main()
