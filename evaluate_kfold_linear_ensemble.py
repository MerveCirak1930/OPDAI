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
    return sv2.SwinTransformerV2(image_size=image_size, in_channels=3, num_classes=1, window_size=16, embed_dim=192, depths=list((2, 2, 18, 2)), num_heads=list((6, 12, 24, 48)))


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
def get_video_test_dict(network, loader, device):
    network.eval()
    vid_scores = {}
    for imgs, paths in loader:
        imgs = imgs.to(device, non_blocking=True)
        preds = network(imgs).detach().float().cpu().view(-1).numpy()
        for p, score in zip(paths, preds):
            vid_key = os.path.dirname(p.replace("\\", "/")) + ".mp4"
            vid_scores.setdefault(vid_key, []).append(float(score))
    return {k: float(np.mean(v)) for k, v in vid_scores.items()}


def calc_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "PLCC": float(pearsonr(y_true, y_pred)[0]),
        "SRCC": float(spearmanr(y_true, y_pred)[0]),
    }


def eval_single_ckpt(network, ckpt_path, train_loader, loaders, modes, phases, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
    network.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in state.items()}, strict=False)
    tr_true, tr_pred = get_train_predictions(network, train_loader, device)
    a, b = np.polyfit(tr_pred, tr_true, deg=1)
    out = {}
    for _, m_tag, _ in modes:
        out[m_tag] = {}
        for phase in phases:
            v_dict = get_video_test_dict(network, loaders[m_tag][phase], device)
            df = pd.read_csv(f"label/test_set{phase}.csv")
            yt, yc = [], []
            for _, row in df.iterrows():
                fname = str(row["file"]).strip()
                if fname in v_dict:
                    yt.append(float(row["mos"]))
                    yc.append(float(np.clip(a * v_dict[fname] + b, 1.0, 5.0)))
            out[m_tag][phase] = calc_metrics(np.array(yt), np.array(yc))
    return out


def main():
    parser = argparse.ArgumentParser(parents=[train_config.build_parser(), data_config.build_parser()])
    parser.add_argument("--kfold_dir", type=str, default="./weights/kfold_5")
    parser.add_argument("--single_ckpt", type=str, default="./weights/finetuned_200ep/sota.pth")
    parser.add_argument("--out_dir", type=str, default="./pred/kfold_linear_ensemble_results")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf = build_transform(input_size=args.image_size, aug="group1_test")
    train_ds = TransformSubset(DFGCFrameDataset(root_dir=args.root_dir, label_file="label/train_set.csv", crop_file=args.crop_file, crop_ratio=args.crop_ratio, sample=args.sample, aug="group1_test"), train_tf)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    def test_collate(batch):
        return torch.stack([it[0] for it in batch], dim=0), [it[1] for it in batch]

    phases = list((1, 2, 3))
    modes = [(True, "with_crop", "With Crop File"), (False, "without_crop", "Without Crop File")]
    loaders = {}
    for use_crop, m_tag, _ in modes:
        tf = build_transform(input_size=args.image_size, aug="group1_test" if use_crop else "test")
        loaders[m_tag] = {}
        for phase in phases:
            crop_csv = f"./crop/test_set{phase}_crop_frame.csv" if use_crop else None
            gen = DFGCFrameTestDataset(args.root_dir, f"label/test_set{phase}.txt", crop_csv, crop_ratio=args.crop_ratio, sample=args.sample)
            loaders[m_tag][phase] = DataLoader(TransformSubset(gen, tf, with_path=True), batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=test_collate)

    network = build_network(args.image_size).to(device)
    print("1/2 Tekli Model (sota.pth) degerlendiriliyor...")
    single_res = eval_single_ckpt(network, args.single_ckpt, train_loader, loaders, modes, phases, device)

    print("2/2 5-Fold Ensemble modelleri (Fold 1..5) degerlendiriliyor...")
    cal_accum = {m_tag: {p: {} for p in phases} for _, m_tag, _ in modes}
    for fold in range(1, 6):
        ckpt = torch.load(os.path.join(args.kfold_dir, f"fold_{fold}_best.pth"), map_location=device, weights_only=False)
        state = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
        network.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in state.items()}, strict=False)
        tr_true, tr_pred = get_train_predictions(network, train_loader, device)
        a, b = np.polyfit(tr_pred, tr_true, deg=1)
        print(f"  -> Fold {fold}/5 tamamlandi")
        for _, m_tag, _ in modes:
            for phase in phases:
                v_dict = get_video_test_dict(network, loaders[m_tag][phase], device)
                for vid, r_score in v_dict.items():
                    cal_accum[m_tag][phase].setdefault(vid, []).append(float(np.clip(a * r_score + b, 1.0, 5.0)))

    ens_res = {}
    lines = ["=== TEKLI MODEL (SOTA.PTH) VS. 5-FOLD ENSEMBLE KARSILASTIRMASI ==="]
    for use_crop, m_tag, m_title in modes:
        ens_res[m_tag] = {}
        lines.append(f"\n>>> {m_title} <<<")
        lines.append(f"{'Metrik (Ortalama)':<18} | {'Tekli Model':<13} | {'5-Fold Ensemble':<15} | {'Fark (Delta)':<14}")
        for phase in phases:
            df = pd.read_csv(f"label/test_set{phase}.csv")
            yt, yc = [], []
            for _, row in df.iterrows():
                fname = str(row["file"]).strip()
                if fname in cal_accum[m_tag][phase]:
                    yt.append(float(row["mos"]))
                    yc.append(float(np.mean(cal_accum[m_tag][phase][fname])))
            ens_res[m_tag][phase] = calc_metrics(np.array(yt), np.array(yc))
        for m in ["MAE", "MSE", "R2", "PLCC", "SRCC"]:
            sm = np.mean([single_res[m_tag][p][m] for p in phases])
            em = np.mean([ens_res[m_tag][p][m] for p in phases])
            lines.append(f"{m:<18} | {sm:<13.6f} | {em:<15.6f} | {em - sm:+.6f}")

    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join(args.out_dir, "comparison_single_vs_ensemble.txt"), "w") as f:
        f.write(report + "\n")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    x = np.arange(3); w = 0.35
    sc = [np.mean([single_res["with_crop"][p][m] for p in phases]) for m in ["R2", "PLCC", "SRCC"]]
    ec = [np.mean([ens_res["with_crop"][p][m] for p in phases]) for m in ["R2", "PLCC", "SRCC"]]
    ax1.bar(x - w/2, sc, w, label="Tekli Model (sota.pth)", color="#5D6D7E", edgecolor="black")
    ax1.bar(x + w/2, ec, w, label="5-Fold Ensemble", color="#1F77B4", edgecolor="black")
    ax1.set_ylim(0.5, 1.0); ax1.set_xticks(x); ax1.set_xticklabels(["R2", "PLCC", "SRCC"], fontweight="bold")
    ax1.set_title("Korelasyon ve Aciklayicilik (Yuksek = Iyi)", fontweight="bold"); ax1.grid(axis="y", linestyle="--", alpha=0.4); ax1.legend()
    for i in range(3):
        ax1.text(x[i]-w/2, sc[i]+0.008, f"{sc[i]:.4f}", ha="center", fontsize=8.5, fontweight="bold")
        ax1.text(x[i]+w/2, ec[i]+0.008, f"{ec[i]:.4f}", ha="center", fontsize=8.5, fontweight="bold", color="#1B4F72")

    x2 = np.arange(2)
    se = [np.mean([single_res["with_crop"][p][m] for p in phases]) for m in ["MAE", "MSE"]]
    ee = [np.mean([ens_res["with_crop"][p][m] for p in phases]) for m in ["MAE", "MSE"]]
    ax2.bar(x2 - w/2, se, w, label="Tekli Model (sota.pth)", color="#5D6D7E", edgecolor="black")
    ax2.bar(x2 + w/2, ee, w, label="5-Fold Ensemble", color="#2CA02C", edgecolor="black")
    ax2.set_ylim(0.0, 0.40); ax2.set_xticks(x2); ax2.set_xticklabels(["MAE", "MSE"], fontweight="bold")
    ax2.set_title("Hata Metrikleri (Dusuk = Iyi)", fontweight="bold"); ax2.grid(axis="y", linestyle="--", alpha=0.4); ax2.legend()
    for i in range(2):
        ax2.text(x2[i]-w/2, se[i]+0.008, f"{se[i]:.4f}", ha="center", fontsize=8.5, fontweight="bold")
        ax2.text(x2[i]+w/2, ee[i]+0.008, f"{ee[i]:.4f}", ha="center", fontsize=8.5, fontweight="bold", color="#145A32")

    plt.suptitle("Tekli Model vs. 5-Fold Ensemble Test Performans Farki (3 Faz Ortalamasi)", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "comparison_single_vs_ensemble.png"), dpi=300, bbox_inches="tight")
    print("Grafik kaydedildi: pred/kfold_linear_ensemble_results/comparison_single_vs_ensemble.png")


if __name__ == "__main__":
    main()
