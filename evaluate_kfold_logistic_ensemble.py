import argparse, logging, os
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

def load_weights(net, path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
    net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in state.items()}, strict=False)
    net.eval()
    return net

@torch.no_grad()
def predict_train(models, loader, device):
    y_true, y_pred = [], []
    for imgs, mos in loader:
        preds = np.mean([m(imgs.to(device, non_blocking=True)).detach().float().cpu().view(-1).numpy() for m in models], axis=0)
        y_pred.extend(preds.tolist())
        y_true.extend(mos.view(-1).float().cpu().numpy().tolist())
    return np.array(y_true, dtype=np.float64), np.array(y_pred, dtype=np.float64)

@torch.no_grad()
def predict_test(models, loader, csv_path, device):
    vid_scores = {}
    for imgs, paths in loader:
        preds = np.mean([m(imgs.to(device, non_blocking=True)).detach().float().cpu().view(-1).numpy() for m in models], axis=0)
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

def main():
    parser = argparse.ArgumentParser(parents=[train_config.build_parser(), data_config.build_parser()])
    parser.add_argument("--single_ckpt", type=str, default="./weights/finetuned_200ep/sota.pth")
    parser.add_argument("--kfold_dir", type=str, default="./weights/kfold_5_logistic")
    parser.add_argument("--out_dir", type=str, default="./pred/kfold_logistic_ensemble_results")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s", handlers=[logging.FileHandler(os.path.join(args.out_dir, "ensemble.log"), mode="w", encoding="utf-8"), logging.StreamHandler()])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    single_models = [load_weights(build_network(args.image_size).to(device), args.single_ckpt, device)]
    ens_models = [load_weights(build_network(args.image_size).to(device), os.path.join(args.kfold_dir, f"fold_{i}_best.pth"), device) for i in range(1, 6)]

    tf = build_transform(input_size=args.image_size, aug="group1_test")
    tr_loader = DataLoader(TransformSubset(DFGCFrameDataset(args.root_dir, "label/train_set.csv", args.crop_file, args.crop_ratio, args.sample, "group1_test"), tf), batch_size=args.batch_size, shuffle=False, num_workers=4)
    yt_s, yp_s = predict_train(single_models, tr_loader, device)
    popt_s = fit_logistic(yp_s, yt_s)
    yt_e, yp_e = predict_train(ens_models, tr_loader, device)
    popt_e = fit_logistic(yp_e, yt_e)

    def test_collate(batch):
        return torch.stack([next(iter(it)) for it in batch], dim=0), [tuple(it)[-1] for it in batch]

    phases = (1, 2, 3)
    res_s, res_e = {}, {}
    for phase in phases:
        gen = DFGCFrameTestDataset(args.root_dir, f"label/test_set{phase}.txt", f"./crop/test_set{phase}_crop_frame.csv", args.crop_ratio, args.sample)
        loader = DataLoader(TransformSubset(gen, tf, with_path=True), batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=test_collate)
        yt, yrs = predict_test(single_models, loader, f"label/test_set{phase}.csv", device)
        _, yre = predict_test(ens_models, loader, f"label/test_set{phase}.csv", device)
        res_s[phase] = calc_metrics(yt, np.clip(logistic_5param(yrs, *popt_s), 1.0, 5.0))
        res_e[phase] = calc_metrics(yt, np.clip(logistic_5param(yre, *popt_e), 1.0, 5.0))
        logging.info(f"Phase {phase} | Tekli MAE={res_s[phase]['MAE']:.4f}, Ensemble MAE={res_e[phase]['MAE']:.4f}")

    s_single = sum(res_s[p]["PLCC"] + res_s[p]["SRCC"] for p in phases) / 6.0
    s_ens = sum(res_e[p]["PLCC"] + res_e[p]["SRCC"] for p in phases) / 6.0
    lines = ["=" * 89, "TEKLI MODEL (SOTA.PTH) VS. 5-FOLD LOJISTIK ENSEMBLE DIS TEST KARSILASTIRMASI", "=" * 89]
    for phase in phases:
        lines.extend([f"\n--- TEST PHASE {phase} ---", f"{'Metrik':<8} | {'Tekli Model':<14} | {'5-Fold Ensemble':<16} | {'Fark (Delta)':<14}"])
        for m in ("MAE", "MSE", "R2", "PLCC", "SRCC"):
            vs, ve = res_s[phase][m], res_e[phase][m]
            lines.append(f"{m:<8} | {vs:<14.6f} | {ve:<16.6f} | {ve - vs:+.6f}")

    lines.extend(["\n--- 3 FAZ ORTALAMASI (MEAN) ---", f"{'Metrik':<8} | {'Tekli Model':<14} | {'5-Fold Ensemble':<16} | {'Fark (Delta)':<14}"])
    mean_s, mean_e = {}, {}
    for m in ("MAE", "MSE", "R2", "PLCC", "SRCC"):
        mean_s[m] = float(np.mean([res_s[p][m] for p in phases]))
        mean_e[m] = float(np.mean([res_e[p][m] for p in phases]))
        lines.append(f"{m:<8} | {mean_s[m]:<14.6f} | {mean_e[m]:<16.6f} | {mean_e[m] - mean_s[m]:+.6f}")
    lines.append(f"Final Skor (S) | {s_single:<14.6f} | {s_ens:<16.6f} | {s_ens - s_single:+.6f}")

    report = "\n".join(lines)
    logging.info("\n" + report)
    with open(os.path.join(args.out_dir, "comparison_single_vs_ensemble.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    x1 = np.arange(2)
    ax1.bar(x1 - 0.17, (mean_s["MAE"], mean_s["MSE"]), width=0.34, label="Tekli Model (Lojistik)", color="#E67E22", edgecolor="black")
    ax1.bar(x1 + 0.17, (mean_e["MAE"], mean_e["MSE"]), width=0.34, label="5-Fold Ensemble (Lojistik)", color="#16A085", edgecolor="black")
    ax1.set_xticks(x1); ax1.set_xticklabels(("MAE ↓", "MSE ↓"), fontweight="bold"); ax1.set_title("Hata Metrikleri (Düşük Daha İyi)", fontweight="bold"); ax1.grid(axis="y", linestyle="--", alpha=0.4); ax1.legend()
    x2 = np.arange(3)
    ax2.bar(x2 - 0.17, (mean_s["R2"], mean_s["PLCC"], mean_s["SRCC"]), width=0.34, label="Tekli Model (Lojistik)", color="#E67E22", edgecolor="black")
    ax2.bar(x2 + 0.17, (mean_e["R2"], mean_e["PLCC"], mean_e["SRCC"]), width=0.34, label="5-Fold Ensemble (Lojistik)", color="#16A085", edgecolor="black")
    ax2.set_ylim(0.65, 1.0); ax2.set_xticks(x2); ax2.set_xticklabels(("R² ↑", "PLCC ↑", "SRCC ↑"), fontweight="bold"); ax2.set_title("Korelasyon ve Açıklayıcılık (Yüksek Daha İyi)", fontweight="bold"); ax2.grid(axis="y", linestyle="--", alpha=0.4); ax2.legend()
    plt.suptitle("Tekli Model vs. 5-Fold Lojistik Ensemble Dış Test Karşılaştırması", fontweight="bold", fontsize=12.5)
    plt.tight_layout(); plt.savefig(os.path.join(args.out_dir, "comparison_single_vs_ensemble.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

if __name__ == "__main__":
    main()
