import os, sys, json, argparse, logging
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import ShuffleSplit

torch.set_num_threads(2)

from train_opdai_optimized import (
    set_seed, build_video_entries, VideoSingleFrameTrainDataset, VideoEvalDataset,
    build_network, predict_video_eval, fit_logistic, logistic_5param, calc_metrics
)
from datasets import build_transform
from loss import LossList
from uilts.lr_scheduler import WarmupCosineSchedule


def train_single_fold(k_total, fold_idx, train_vids, val_vids, args, device):
    fold_dir = os.path.join(args.base_dir, f"fold_{fold_idx}")
    os.makedirs(fold_dir, exist_ok=True)
    log_file = os.path.join(fold_dir, f"train_fold_{fold_idx}.log")
    logger = logging.getLogger(f"K{k_total}_F{fold_idx}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s - %(message)s"))
    logger.addHandler(fh)
    logger.addHandler(logging.StreamHandler(sys.stdout))

    train_tf = build_transform(input_size=(256, 256), aug="group1")
    clean_tf = build_transform(input_size=(256, 256), aug="test")

    tr_ld = DataLoader(VideoSingleFrameTrainDataset(train_vids, train_tf, 1.3), batch_size=32, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    tr_cal_ld = DataLoader(VideoEvalDataset(train_vids, clean_tf, 1.3), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    va_ld = DataLoader(VideoEvalDataset(val_vids, clean_tf, 1.3), batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    net = build_network((256, 256)).to(device)
    init_ck = torch.load("./weights/swinv2_pytorch.pth", map_location=device, weights_only=False)
    init_sd = init_ck.get("state_dict", init_ck.get("model", init_ck)) if isinstance(init_ck, dict) else init_ck
    net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in init_sd.items()}, strict=False)
    criterion = LossList(["NormInNorm+KL"], [1.0], 32)
    optimizer = torch.optim.AdamW(net.parameters(), lr=8e-5, weight_decay=0.05, betas=(0.9, 0.99))
    scheduler = WarmupCosineSchedule(optimizer, 20 * len(tr_ld), args.epochs * len(tr_ld), 8e-5)
    scaler = torch.amp.GradScaler("cuda")

    best_s, best_ep = -1.0, 0
    best_ckpt = os.path.join(args.base_dir, f"fold_{fold_idx}_best.pth")

    for ep in range(1, args.epochs + 1):
        net.train()
        losses = []
        for imgs, mos in tr_ld:
            imgs, mos = imgs.to(device, non_blocking=True), mos.to(device, non_blocking=True)
            scheduler.apply()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = criterion(net(imgs), mos)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.item()))

        yt_v, yp_v = predict_video_eval(net, va_ld, device, use_tta=True)
        m_raw = calc_metrics(yt_v, yp_v)
        val_s = 0.5 * (m_raw["PLCC"] + m_raw["SRCC"])
        logger.info(f"[K={k_total} Fold {fold_idx}] Epoch {ep}/{args.epochs} | Loss: {np.mean(losses):.5f} | Val PLCC: {m_raw['PLCC']:.4f} | Val SRCC: {m_raw['SRCC']:.4f} | Val S: {val_s:.4f}")
        if val_s > best_s:
            best_s, best_ep = val_s, ep
            torch.save({"epoch": ep, "val_s": best_s, "state_dict": net.state_dict()}, best_ckpt)

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    net.load_state_dict(ckpt["state_dict"])
    yt_tr, yp_tr = predict_video_eval(net, tr_cal_ld, device, use_tta=True)
    yt_va, yp_va = predict_video_eval(net, va_ld, device, use_tta=True)

    a, b = np.polyfit(yp_tr, yt_tr, deg=1)
    popt = fit_logistic(yp_tr, yt_tr)

    yc_lin = np.clip(a * yp_va + b, 1.0, 5.0)
    yc_log = np.clip(logistic_5param(yp_va, *popt), 1.0, 5.0)

    res = {
        "fold": fold_idx,
        "best_epoch": best_ep,
        "raw": calc_metrics(yt_va, yp_va),
        "linear": calc_metrics(yt_va, yc_lin),
        "logistic": calc_metrics(yt_va, yc_log),
        "lin_params": [float(a), float(b)],
        "log_params": [float(x) for x in popt],
    }
    with open(os.path.join(fold_dir, f"fold_{fold_idx}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    logger.info(f"[K={k_total} Fold {fold_idx}] TAMAMLANDI | Best Ep: {best_ep} | Val S: {best_s:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k_total", type=int, required=True)
    ap.add_argument("--folds", type=str, required=True)
    ap.add_argument("--base_dir", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--root_dir", type=str, default="/mnt/data_storage/commons/Merve/DFGC2022_Dataset")
    args = ap.parse_args()

    set_seed(42)
    os.makedirs(args.base_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_videos = build_video_entries(args.root_dir, "label/train_set.csv", "./crop/train_crop_frame.csv")
    splits = list(ShuffleSplit(n_splits=args.k_total, train_size=600, test_size=100, random_state=42).split(all_videos))
    for f_idx in [int(x.strip()) for x in args.folds.split(",")]:
        tr_idx, va_idx = splits[f_idx - 1]
        train_single_fold(args.k_total, f_idx, [all_videos[i] for i in tr_idx], [all_videos[i] for i in va_idx], args, device)


if __name__ == "__main__":
    main()
