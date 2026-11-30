import argparse
import json
import logging
import os
import random

import numpy as np
from scipy.optimize import curve_fit

def _logistic_5p(x, b1, b2, b3, b4, b5):
    z = np.clip(b2 * (x - b3), -60.0, 60.0)
    return b1 * (0.5 - 1.0 / (1.0 + np.exp(z))) + b4 * x + b5

def _fit_and_apply_logistic(x_tr, y_tr, x_val):
    p0 = [
        float(np.max(y_tr) - np.min(y_tr)),
        1.0 / (float(np.std(x_tr)) + 1e-6),
        float(np.mean(x_tr)),
        0.05,
        float(np.mean(y_tr)),
    ]
    try:
        popt, _ = curve_fit(_logistic_5p, x_tr, y_tr, p0=p0, maxfev=15000)
        return np.clip(_logistic_5p(x_val, *popt), 1.0, 5.0)
    except Exception:
        a, b = np.polyfit(x_tr, y_tr, deg=1)
        return np.clip(a * x_val + b, 1.0, 5.0)

import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Subset

import swintransformerv2 as sv2
from configs import data_config, train_config
from datasets import DFGCFrameDataset, TransformSubset, build_transform
from loss import LossList
from uilts.lr_scheduler import MultiStepLR, WarmupCosineSchedule


def create_file_logger(name, file_path, to_console=False):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(file_path, mode="w", encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    if to_console:
        sh = logging.StreamHandler()
        sh.setFormatter(formatter)
        logger.addHandler(sh)

    return logger


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def load_pretrained(network, path, device):
    state = torch.load(path, map_location=device, weights_only=False)
    if isinstance(state, dict):
        state = state.get("state_dict", state.get("model", state))
    clean_state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    network.load_state_dict(clean_state, strict=False)


@torch.no_grad()
def predict_loader(network, loader, device):
    network.eval()
    y_true, y_pred = [], []
    for imgs, mos in loader:
        imgs = imgs.to(device, non_blocking=True)
        preds = network(imgs).detach().float().cpu().view(-1).numpy()
        targets = mos.view(-1).float().cpu().numpy()
        y_pred.extend(preds.tolist())
        y_true.extend(targets.tolist())
    return np.array(y_true, dtype=np.float64), np.array(y_pred, dtype=np.float64)


def compute_raw_and_calibrated_metrics(train_true, train_pred, val_true, val_pred):
    raw_mae = float(mean_absolute_error(val_true, val_pred))
    raw_mse = float(mean_squared_error(val_true, val_pred))
    raw_r2 = float(r2_score(val_true, val_pred))
    raw_plcc = float(pearsonr(val_true, val_pred)[0]) if len(val_true) > 1 else 0.0
    raw_srcc = float(spearmanr(val_true, val_pred)[0]) if len(val_true) > 1 else 0.0

    a, b = 1.0, 0.0
    if np.std(train_pred) > 1e-8:
        cal_pred = _fit_and_apply_logistic(train_pred, train_true, val_pred)
    else:
        cal_pred = np.clip(val_pred + float(np.mean(train_true) - np.mean(train_pred)), 1.0, 5.0)

    cal_mae = float(mean_absolute_error(val_true, cal_pred))
    cal_mse = float(mean_squared_error(val_true, cal_pred))
    cal_r2 = float(r2_score(val_true, cal_pred))
    cal_plcc = float(pearsonr(val_true, cal_pred)[0]) if len(val_true) > 1 else 0.0
    cal_srcc = float(spearmanr(val_true, cal_pred)[0]) if len(val_true) > 1 else 0.0

    return {
        "raw": {"MAE": raw_mae, "MSE": raw_mse, "R2": raw_r2, "PLCC": raw_plcc, "SRCC": raw_srcc},
        "cal": {"MAE": cal_mae, "MSE": cal_mse, "R2": cal_r2, "PLCC": cal_plcc, "SRCC": cal_srcc},
        "calib_a": float(a),
        "calib_b": float(b),
        "cal_pred": cal_pred,
    }




def train_kfold(args):
    os.makedirs(args.save_path, exist_ok=True)

    raw_log_path = os.path.join(args.save_path, f"raw_detailed_folds_{chr(95).join(map(str, args.folds))}.log")
    cal_log_path = os.path.join(args.save_path, f"calibrated_detailed_folds_{chr(95).join(map(str, args.folds))}.log")
    raw_summary_path = os.path.join(args.save_path, f"raw_summary_folds_{chr(95).join(map(str, args.folds))}.txt")
    cal_summary_path = os.path.join(args.save_path, f"calibrated_summary_folds_{chr(95).join(map(str, args.folds))}.txt")
    json_path = os.path.join(args.save_path, f"kfold_metrics_folds_{chr(95).join(map(str, args.folds))}.json")

    raw_logger = create_file_logger("train.kfold.raw", raw_log_path, to_console=True)
    cal_logger = create_file_logger("train.kfold.cal", cal_log_path, to_console=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_logger.info("5-Fold Cross-Validation Baslatildi (HAM TAHMIN LOGU) | Cihaz: %s", device)
    cal_logger.info("5-Fold Cross-Validation Baslatildi (KALIBRE EDILMIS 1-5 MOS LOGU) | Cihaz: %s", device)

    base_dataset = DFGCFrameDataset(
        root_dir=args.root_dir,
        label_file=args.label_file,
        crop_file=args.crop_file,
        crop_ratio=args.crop_ratio,
        sample=args.sample,
        extra_data=args.extra_data,
        aug="test",
    )

    train_transform = build_transform(input_size=args.image_size, aug=args.data_augmentation)
    val_transform = build_transform(input_size=args.image_size, aug="test")

    k_folds = 5
    kfold = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    indices = np.arange(len(base_dataset))

    fold_raw_maes = []
    fold_cal_maes = []
    fold_best_records = []
    fold_scatter_data = []
    use_amp = device.type == "cuda"

    header_line = "%-8s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s" % (
        "Epoch", "TrainLoss", "MAE", "MSE", "R2", "PLCC", "SRCC"
    )

    for fold, (train_idx, val_idx) in enumerate(kfold.split(indices), start=1):
        if fold not in args.folds:
            continue
        for lg, tag in [(raw_logger, "HAM TAHMIN"), (cal_logger, "KALIBRE EDILMIS (1-5 MOS)")]:
            lg.info("\n=================================================================================")
            lg.info("FOLD %d / %d - %s SKORLARI", fold, k_folds, tag)
            lg.info("=================================================================================")
            lg.info(header_line)
            lg.info("-" * 81)

        train_sub = TransformSubset(Subset(base_dataset, train_idx), train_transform)
        train_eval_sub = TransformSubset(Subset(base_dataset, train_idx), val_transform)
        val_sub = TransformSubset(Subset(base_dataset, val_idx), val_transform)

        train_loader = DataLoader(
            train_sub, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=use_amp
        )
        train_eval_loader = DataLoader(
            train_eval_sub, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=4, pin_memory=use_amp
        )
        val_loader = DataLoader(
            val_sub, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=4, pin_memory=use_amp
        )
        num_batches = len(train_loader)

        network = build_network(args.image_size).to(device)
        if args.ckpt and os.path.exists(args.ckpt):
            load_pretrained(network, args.ckpt, device)

        criterion = LossList(args.loss_list, args.loss_weight, args.batch_size)
        betas = tuple(args.betas)
        if args.opt == "Adam":
            optimizer = torch.optim.Adam(network.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=betas)
        else:
            optimizer = torch.optim.AdamW(network.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=betas)

        if args.scheduler == "MultiStep":
            lr_scheduler = MultiStepLR(optimizer, milestones=args.mile_stone, gamma=args.gamma)
        else:
            total_steps = num_batches * args.total_epoches
            warmup_step = num_batches * args.warmup if args.warmup_type == "epoch" else args.warmup
            lr_scheduler = WarmupCosineSchedule(optimizer, warmup_step, total_steps, args.lr, start_step=0)

        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        best_record = {"raw": {"PLCC": -1.0}}
        best_scatter = None
        best_ckpt_path = os.path.join(args.save_path, f"fold_{fold}_best.pth")

        for epoch in range(args.total_epoches):
            network.train()
            running_loss = 0.0
            for imgs, mos in train_loader:
                if isinstance(lr_scheduler, WarmupCosineSchedule):
                    lr_scheduler.apply()
                imgs = imgs.to(device, non_blocking=True)
                mos = mos.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    pred = network(imgs)
                    loss = criterion(pred.float(), mos.float())
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running_loss += float(loss.detach())

            if isinstance(lr_scheduler, MultiStepLR):
                lr_scheduler.on_epoch_end(epoch + 1)

            tr_true, tr_pred = predict_loader(network, train_eval_loader, device)
            va_true, va_pred = predict_loader(network, val_loader, device)
            res = compute_raw_and_calibrated_metrics(tr_true, tr_pred, va_true, va_pred)
            avg_loss = running_loss / max(1, num_batches)

            r = res["raw"]
            raw_logger.info(
                "%-8d | %-10.6f | %-10.6f | %-10.6f | %-10.6f | %-10.6f | %-10.6f",
                epoch + 1, avg_loss, r["MAE"], r["MSE"], r["R2"], r["PLCC"], r["SRCC"]
            )

            c = res["cal"]
            cal_logger.info(
                "%-8d | %-10.6f | %-10.6f | %-10.6f | %-10.6f | %-10.6f | %-10.6f",
                epoch + 1, avg_loss, c["MAE"], c["MSE"], c["R2"], c["PLCC"], c["SRCC"]
            )

            if r["PLCC"] > best_record["raw"]["PLCC"]:
                best_record = {
                    "fold": fold,
                    "epoch": epoch + 1,
                    "loss": avg_loss,
                    "raw": res["raw"],
                    "cal": res["cal"],
                    "calib_a": res["calib_a"],
                    "calib_b": res["calib_b"],
                }
                best_scatter = {
                    "fold": fold,
                    "y_true": [round(float(v), 5) for v in va_true],
                    "y_raw": [round(float(v), 5) for v in va_pred],
                    "y_cal": [round(float(v), 5) for v in res["cal_pred"]],
                }
                torch.save(
                    {
                        "state_dict": network.state_dict(),
                        "metrics": best_record,
                        "calib_a": res["calib_a"],
                        "calib_b": res["calib_b"],
                    },
                    best_ckpt_path,
                )

        fold_raw_maes.append(best_record["raw"]["MAE"])
        fold_cal_maes.append(best_record["cal"]["MAE"])
        fold_best_records.append(best_record)
        fold_scatter_data.append(best_scatter)

        r_best = best_record["raw"]
        raw_logger.info("-" * 81)
        raw_logger.info(
            "FOLD %d SONU (En Iyi Epoch: %d) -> MAE: %.6f | MSE: %.6f | R2: %.6f | PLCC: %.6f | SRCC: %.6f",
            fold, best_record["epoch"], r_best["MAE"], r_best["MSE"], r_best["R2"], r_best["PLCC"], r_best["SRCC"]
        )
        raw_logger.info("=================================================================================\n")

        c_best = best_record["cal"]
        cal_logger.info("-" * 81)
        cal_logger.info(
            "FOLD %d SONU (En Iyi Epoch: %d) -> MAE: %.6f | MSE: %.6f | R2: %.6f | PLCC: %.6f | SRCC: %.6f",
            fold, best_record["epoch"], c_best["MAE"], c_best["MSE"], c_best["R2"], c_best["PLCC"], c_best["SRCC"]
        )
        cal_logger.info("=================================================================================\n")

    raw_mae_mean, raw_mae_std = float(np.mean(fold_raw_maes)), float(np.std(fold_raw_maes))
    cal_mae_mean, cal_mae_std = float(np.mean(fold_cal_maes)), float(np.std(fold_cal_maes))

    raw_logger.info("*********************************************************************************")
    raw_logger.info("5-FOLD CROSS-VALIDATION FINAL MAE OZETI (HAM TAHMIN)")
    raw_logger.info("*********************************************************************************")
    for idx, score in enumerate(fold_raw_maes, start=1):
        raw_logger.info("Fold %d Ham MAE Skoru : %.6f", idx, score)
    raw_logger.info("-" * 60)
    raw_logger.info("5-Fold Ham MAE Ortalama (Mean)      : %.6f", raw_mae_mean)
    raw_logger.info("5-Fold Ham MAE Standart Sapma (Std) : %.6f", raw_mae_std)
    raw_logger.info("Ham MAE (Mean +- Std)               : %.6f +- %.6f", raw_mae_mean, raw_mae_std)
    raw_logger.info("*********************************************************************************")

    cal_logger.info("*********************************************************************************")
    cal_logger.info("5-FOLD CROSS-VALIDATION FINAL MAE OZETI (KALIBRE EDILMIS 1-5 MOS)")
    cal_logger.info("*********************************************************************************")
    for idx, score in enumerate(fold_cal_maes, start=1):
        cal_logger.info("Fold %d Kalibre MAE Skoru : %.6f", idx, score)
    cal_logger.info("-" * 60)
    cal_logger.info("5-Fold Kalibre MAE Ortalama (Mean)      : %.6f", cal_mae_mean)
    cal_logger.info("5-Fold Kalibre MAE Standart Sapma (Std) : %.6f", cal_mae_std)
    cal_logger.info("Kalibre MAE (Mean +- Std)               : %.6f +- %.6f", cal_mae_mean, cal_mae_std)
    cal_logger.info("*********************************************************************************")

    with open(raw_summary_path, "w", encoding="utf-8") as f:
        f.write("=========================================================================\n")
        f.write("HAM TAHMIN (RAW) 5-FOLD CROSS-VALIDATION SONUCLARI\n")
        f.write("=========================================================================\n")
        for i, rec in enumerate(fold_best_records, start=1):
            r = rec["raw"]
            f.write(f"Fold {i} (Epoch {rec['epoch']}): MAE={r['MAE']:.6f}, MSE={r['MSE']:.6f}, R2={r['R2']:.6f}, PLCC={r['PLCC']:.6f}, SRCC={r['SRCC']:.6f}\n")
        f.write("\n--- Ham MAE Ozet Istatistikleri ---\n")
        f.write(f"MAE Mean (Ortalama)      : {raw_mae_mean:.6f}\n")
        f.write(f"MAE Std (Standart Sapma) : {raw_mae_std:.6f}\n")
        f.write(f"MAE (Mean +- Std)        : {raw_mae_mean:.6f} +- {raw_mae_std:.6f}\n")

    with open(cal_summary_path, "w", encoding="utf-8") as f:
        f.write("=========================================================================\n")
        f.write("KALIBRE EDILMIS (CALIBRATED 1-5 MOS) 5-FOLD CROSS-VALIDATION SONUCLARI\n")
        f.write("=========================================================================\n")
        for i, rec in enumerate(fold_best_records, start=1):
            c = rec["cal"]
            f.write(f"Fold {i} (Epoch {rec['epoch']}): MAE={c['MAE']:.6f}, MSE={c['MSE']:.6f}, R2={c['R2']:.6f}, PLCC={c['PLCC']:.6f}, SRCC={c['SRCC']:.6f}\n")
        f.write("\n--- Kalibre Edilmis MAE Ozet Istatistikleri ---\n")
        f.write(f"MAE Mean (Ortalama)      : {cal_mae_mean:.6f}\n")
        f.write(f"MAE Std (Standart Sapma) : {cal_mae_std:.6f}\n")
        f.write(f"MAE (Mean +- Std)        : {cal_mae_mean:.6f} +- {cal_mae_std:.6f}\n")

    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump({"folds": fold_best_records, "scatter": fold_scatter_data, "summary": {"raw_MAE_mean": raw_mae_mean, "raw_MAE_std": raw_mae_std, "cal_MAE_mean": cal_mae_mean, "cal_MAE_std": cal_mae_std}}, jf, indent=2)


if __name__ == "__main__":
    set_seed(42)
    parser = argparse.ArgumentParser(parents=[train_config.build_parser(), data_config.build_parser()])
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(1, 6)))
    args = parser.parse_args()
    train_kfold(args)
