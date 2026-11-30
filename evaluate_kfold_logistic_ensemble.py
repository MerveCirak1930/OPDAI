import argparse
import os
import numpy as np
import pandas as pd
import torch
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
    p0 = [
        float(np.max(y_true) - np.min(y_true)),
        1.0 / (float(np.std(y_pred)) + 1e-6),
        float(np.mean(y_pred)),
        0.05,
        float(np.mean(y_true)),
    ]
    try:
        popt, _ = curve_fit(logistic_5param, y_pred, y_true, p0=p0, maxfev=20000)
        return popt
    except Exception:
        a, b = np.polyfit(y_pred, y_true, deg=1)
        return np.array([0.0, 1.0, 0.0, a, b])


def build_network(image_size):
    if isinstance(image_size, (list, tuple)):
        image_size = int(next(iter(image_size)))
    return sv2.SwinTransformerV2(
        image_size=image_size,
        in_channels=3,
        num_classes=1,
        window_size=16,
        embed_dim=192,
        depths=(2, 2, 18, 2),
        num_heads=(6, 12, 24, 48),
    )


@torch.no_grad()
def predict_train(models, loader, device):
    y_true, y_pred = [], []
    for imgs, mos in loader:
        imgs = imgs.to(device, non_blocking=True)
        fold_preds = [m(imgs).detach().float().cpu().view(-1).numpy() for m in models]
        y_pred.extend(np.mean(fold_preds, axis=0).tolist())
        y_true.extend(mos.view(-1).float().cpu().numpy().tolist())
    return np.array(y_true, dtype=np.float64), np.array(y_pred, dtype=np.float64)


@torch.no_grad()
def predict_test(models, loader, csv_path, device):
    vid_scores = {}
    for imgs, paths in loader:
        imgs = imgs.to(device, non_blocking=True)
        fold_preds = np.mean([m(imgs).detach().float().cpu().view(-1).numpy() for m in models], axis=0)
        for p, sc in zip(paths, fold_preds):
            vid_key = os.path.dirname(p.replace("\\", "/")) + ".mp4"
            vid_scores.setdefault(vid_key, []).append(float(sc))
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
    parser.add_argument("--kfold_dir", type=str, default="./weights/kfold_5_logistic")
    parser.add_argument("--out_dir", type=str, default="./pred/kfold_logistic_ensemble_results")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models = []
    for fold in range(1, 6):
        net = build_network(args.image_size).to(device)
        ckpt = torch.load(os.path.join(args.kfold_dir, f"fold_{fold}_best.pth"), map_location=device, weights_only=False)
        state = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
        net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in state.items()}, strict=False)
        net.eval()
        models.append(net)

    tf = build_transform(input_size=args.image_size, aug="group1_test")
    tr_ds = TransformSubset(DFGCFrameDataset(args.root_dir, "label/train_set.csv", args.crop_file, args.crop_ratio, args.sample, "group1_test"), tf)
    tr_true, tr_pred = predict_train(models, DataLoader(tr_ds, batch_size=args.batch_size, shuffle=False, num_workers=4), device)
    popt = fit_logistic(tr_pred, tr_true)
    b1, b2, b3, b4, b5 = (float(v) for v in popt)

    def test_collate(batch):
        imgs = [next(iter(it)) for it in batch]
        paths = [tuple(it)[-1] for it in batch]
        return torch.stack(imgs, dim=0), paths

    lines = [
        "=========================================================================================",
        "5-FOLD LOJISTIK ENSEMBLE TEST SONUCLARI (WITH CROP FILE)",
        f"Lojistik Params: b1={b1:.4f}, b2={b2:.4f}, b3={b3:.4f}, b4={b4:.4f}, b5={b5:.4f}",
        "=========================================================================================",
    ]
    res = {}
    for phase in (1, 2, 3):
        gen = DFGCFrameTestDataset(args.root_dir, f"label/test_set{phase}.txt", f"./crop/test_set{phase}_crop_frame.csv", args.crop_ratio, args.sample)
        loader = DataLoader(TransformSubset(gen, tf, with_path=True), batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=test_collate)
        yt, yr = predict_test(models, loader, f"label/test_set{phase}.csv", device)
        yc = np.clip(logistic_5param(yr, *popt), 1.0, 5.0)
        res[phase] = {
            "MAE": float(mean_absolute_error(yt, yc)),
            "MSE": float(mean_squared_error(yt, yc)),
            "R2": float(r2_score(yt, yc)),
            "PLCC": float(next(iter(pearsonr(yt, yc)))),
            "SRCC": float(next(iter(spearmanr(yt, yc)))),
        }

    s_score = sum(res[p]["PLCC"] + res[p]["SRCC"] for p in (1, 2, 3)) / 6.0
    lines.append(f"{'Metrik':<8} | {'Phase 1':<12} | {'Phase 2':<12} | {'Phase 3':<12} | {'Ortalama':<12}")
    for m in ("MAE", "MSE", "R2", "PLCC", "SRCC"):
        v1, v2, v3 = res[1][m], res[2][m], res[3][m]
        lines.append(f"{m:<8} | {v1:<12.6f} | {v2:<12.6f} | {v3:<12.6f} | {np.mean((v1, v2, v3)):<12.6f}")
    lines.append(f"Final Skor (S = (PLCC1+SRCC1+PLCC2+SRCC2+PLCC3+SRCC3)/6) : {s_score:.6f}")

    out_txt = "\n".join(lines)
    print("\n" + out_txt)
    with open(os.path.join(args.out_dir, "ensemble_logistic_summary.txt"), "w", encoding="utf-8") as f:
        f.write(out_txt + "\n")


if __name__ == "__main__":
    main()
