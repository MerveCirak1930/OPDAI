import argparse, logging, os, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.optimize import curve_fit
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import swintransformerv2 as sv2
from configs import data_config, train_config
from datasets import _read_video_frame, _crop_box, build_transform, DFGCFrameTestDataset, TransformSubset
from uilts.aug import group1_aug_train
from loss import LossList
from uilts.lr_scheduler import WarmupCosineSchedule


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def build_video_entries(root_dir, label_file, crop_file):
    crop_df = pd.read_csv(crop_file)
    crop_by_video = {}
    for row in crop_df.itertuples(index=False):
        if row.x == -1:
            continue
        p0, p1, p2 = str(row.image_path).split("/")
        vid_key = f"{p0}/{p1}.mp4"
        stem, _ = os.path.splitext(p2)
        crop_by_video.setdefault(vid_key, []).append((int(stem), (row.x, row.y, row.w, row.h)))

    df = pd.read_csv(label_file)
    videos = []
    for row in df.itertuples(index=False):
        v_rel = str(row.file).strip()
        mp4_full = os.path.join(root_dir, v_rel.replace("/", "_frame/"))
        entries = crop_by_video.get(v_rel, [])
        if os.path.exists(mp4_full) and entries:
            videos.append((v_rel, mp4_full, entries, float(row.mos)))
    return videos


class VideoSingleFrameTrainDataset(Dataset):
    def __init__(self, video_list, transform, crop_ratio=1.3, aug="group1"):
        self.video_list = video_list
        self.transform = transform
        self.crop_ratio = crop_ratio
        self.aug = aug

    def __len__(self):
        return len(self.video_list)

    def __getitem__(self, idx):
        _, mp4_full, entries, mos = self.video_list[idx]
        frame_num, (x, y, w, h) = random.choice(entries)
        img = _read_video_frame(mp4_full, frame_num)
        if self.aug == "group1":
            img = group1_aug_train(img)
        try:
            img = img.crop(_crop_box(img, x, y, w, h, self.crop_ratio))
        except Exception:
            pass
        return self.transform(img), torch.tensor(mos, dtype=torch.float32)


class VideoEvalDataset(Dataset):
    def __init__(self, video_list, transform, crop_ratio=1.3, positions=(0.25, 0.50, 0.75)):
        self.samples = []
        for v_rel, mp4_full, entries, mos in video_list:
            for p in positions:
                idx_pos = min(int(len(entries) * p), len(entries) - 1)
                frame_num, bbox = entries[idx_pos]
                self.samples.append((v_rel, mp4_full, frame_num, bbox, mos))
        self.transform = transform
        self.crop_ratio = crop_ratio

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        v_rel, mp4_full, frame_num, (x, y, w, h), mos = self.samples[idx]
        img = _read_video_frame(mp4_full, frame_num)
        try:
            img = img.crop(_crop_box(img, x, y, w, h, self.crop_ratio))
        except Exception:
            pass
        return self.transform(img), float(mos), v_rel


def build_network(image_size):
    if isinstance(image_size, (list, tuple)):
        image_size = int(next(iter(image_size)))
    return sv2.SwinTransformerV2(
        image_size=image_size,
        in_channels=3,
        num_classes=1,
        window_size=16,
        embed_dim=192,
        depths=list((2, 2, 18, 2)),
        num_heads=list((6, 12, 24, 48)),
    )


@torch.no_grad()
def predict_video_eval(model, loader, device, use_tta=False):
    model.eval()
    vid_preds, vid_true = {}, {}
    for imgs, mos, v_rels in loader:
        imgs = imgs.to(device, non_blocking=True)
        p1 = model(imgs).detach().float().cpu().view(-1).numpy()
        if use_tta:
            p2 = model(torch.flip(imgs, dims=list((-1,)))).detach().float().cpu().view(-1).numpy()
            preds = 0.5 * (p1 + p2)
        else:
            preds = p1
        for vr, pr, gt in zip(v_rels, preds, mos):
            vid_preds.setdefault(vr, []).append(float(pr))
            vid_true[vr] = float(gt)
    keys = sorted(vid_preds.keys())
    return np.array([vid_true[k] for k in keys], dtype=np.float64), np.array([np.mean(vid_preds[k]) for k in keys], dtype=np.float64)


@torch.no_grad()
def predict_test_set(model, loader, csv_path, device, use_tta=False):
    model.eval()
    vid_scores = {}
    for imgs, paths in loader:
        imgs = imgs.to(device, non_blocking=True)
        p1 = model(imgs).detach().float().cpu().view(-1).numpy()
        if use_tta:
            p2 = model(torch.flip(imgs, dims=list((-1,)))).detach().float().cpu().view(-1).numpy()
            preds = 0.5 * (p1 + p2)
        else:
            preds = p1
        for p, sc in zip(paths, preds):
            vid_scores.setdefault(os.path.dirname(p.replace("\\", "/")) + ".mp4", []).append(float(sc))
    df = pd.read_csv(csv_path)
    yt, yp = [], []
    for _, row in df.iterrows():
        fn = str(row["file"]).strip()
        if fn in vid_scores:
            yt.append(float(row["mos"]))
            yp.append(float(np.mean(vid_scores[fn])))
    return np.array(yt, dtype=np.float64), np.array(yp, dtype=np.float64)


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
    parser.add_argument("--save_dir", type=str, default="./weights/opdai_optimized")
    parser.add_argument("--out_dir", type=str, default="./pred/opdai_optimized_results")
    args = parser.parse_args()

    set_seed(42)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s", handlers=[logging.FileHandler(os.path.join(args.save_dir, "train_opdai_opt.log"), mode="w", encoding="utf-8"), logging.StreamHandler()])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpus = torch.cuda.device_count()
    logging.info(f"OPDAI Makale Optimizasyonlu Tekli Egitim Basladi | GPU Sayisi: {n_gpus}")

    all_videos = build_video_entries(args.root_dir, args.label_file, args.crop_file)
    random.Random(42).shuffle(all_videos)
    train_videos, val_videos = all_videos[:600], all_videos[600:]
    logging.info(f"Video Bolmesi: {len(train_videos)} Egitim Videosu / {len(val_videos)} Dogrulama Videosu")

    train_tf = build_transform(input_size=args.image_size, aug="group1")
    clean_tf = build_transform(input_size=args.image_size, aug="test")

    train_loader = DataLoader(VideoSingleFrameTrainDataset(train_videos, train_tf, args.crop_ratio, "group1"), batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=True)
    train_eval_loader = DataLoader(VideoEvalDataset(train_videos, clean_tf, args.crop_ratio), batch_size=args.batch_size, shuffle=False, num_workers=4)
    val_loader = DataLoader(VideoEvalDataset(val_videos, clean_tf, args.crop_ratio), batch_size=args.batch_size, shuffle=False, num_workers=4)

    net = build_network(args.image_size).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    state = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
    net.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in state.items()}, strict=False)
    if n_gpus > 1:
        net = nn.DataParallel(net)

    criterion = LossList(args.loss_list, args.loss_weight, args.batch_size)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=tuple(args.betas))
    scheduler = WarmupCosineSchedule(optimizer, warmup_steps=args.warmup * len(train_loader), total_steps=args.total_epoches * len(train_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    best_score = -1.0
    best_path = os.path.join(args.save_dir, "sota_opdai_opt.pth")

    for epoch in range(1, args.total_epoches + 1):
        net.train()
        total_loss = 0.0
        for imgs, mos in train_loader:
            imgs, mos = imgs.to(device, non_blocking=True), mos.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=True):
                loss = criterion(net(imgs).view(-1), mos)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item())

        yt_val, yp_val = predict_video_eval(net, val_loader, device, use_tta=False)
        m_val = calc_metrics(yt_val, yp_val)
        val_s = 0.5 * (m_val["PLCC"] + m_val["SRCC"])
        logging.info(f"Epoch {epoch:03d}/{args.total_epoches} | Loss: {total_loss/len(train_loader):.5f} | Val PLCC: {m_val['PLCC']:.4f} | Val SRCC: {m_val['SRCC']:.4f} | Val S: {val_s:.4f}")

        if val_s > best_score:
            best_score = val_s
            raw_state = net.module.state_dict() if isinstance(net, nn.DataParallel) else net.state_dict()
            torch.save({"state_dict": raw_state, "epoch": epoch, "val_S": val_s}, best_path)
            logging.info(f"  --> En iyi model guncellendi (Epoch {epoch}, Val S={val_s:.6f})")

    logging.info("\nEgitim Tamamlandi! TTA ONCESI vs SONRASI dis test karsilastirmasi baslatiliyor...")
    eval_net = build_network(args.image_size).to(device)
    best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
    eval_net.load_state_dict(best_ckpt["state_dict"])
    if n_gpus > 1:
        eval_net = nn.DataParallel(eval_net)

    yt_tr, yp_tr = predict_video_eval(eval_net, train_eval_loader, device, use_tta=True)
    a, b = np.polyfit(yp_tr, yt_tr, deg=1)
    popt = fit_logistic(yp_tr, yt_tr)

    def test_collate(batch):
        return torch.stack([next(iter(it)) for it in batch], dim=0), [tuple(it)[-1] for it in batch]

    eval_data = {}
    for tag, sample_cfg, tta_flag in (("BEFORE", 10, False), ("AFTER", list((0.25, 0.50, 0.75)), True)):
        eval_data[tag] = {"LIN": {}, "LOG": {}}
        for phase in (1, 2, 3):
            gen = DFGCFrameTestDataset(args.root_dir, f"label/test_set{phase}.txt", f"./crop/test_set{phase}_crop_frame.csv", args.crop_ratio, sample_cfg)
            loader = DataLoader(TransformSubset(gen, clean_tf, with_path=True), batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=test_collate)
            yt, yr = predict_test_set(eval_net, loader, f"label/test_set{phase}.csv", device, use_tta=tta_flag)
            eval_data[tag]["LIN"][phase] = calc_metrics(yt, np.clip(a * yr + b, 1.0, 5.0))
            eval_data[tag]["LOG"][phase] = calc_metrics(yt, np.clip(logistic_5param(yr, *popt), 1.0, 5.0))

    lines = [
        "=" * 95,
        f"OPDAI MAKALE OPTIMIZASYONU (Best Epoch: {best_ckpt['epoch']}) — 3-KARE + TTA ONCESI vs. SONRASI",
        "ONCESI: 10 Kare, TTA Yok | SONRASI: 3 Kare [0.25, 0.50, 0.75] + Deterministik 2 Yonlu H-Flip TTA",
        "=" * 95,
    ]
    for cal_key, cal_title in (("LIN", "LINEER KALIBRASYON SONUCLARI"), ("LOG", "5-PARAMETRELI LOJISTIK KALIBRASYON SONUCLARI")):
        lines.append(f"\n>>> {cal_title} <<<")
        lines.append(f"{'Kapsam / Metrik':<24} | {'ONCESI (10 Kare)':<18} | {'SONRASI (3K+TTA)':<18} | {'FARK (Delta)':<14}")
        lines.append("-" * 82)
        for phase in (1, 2, 3):
            b_m = eval_data["BEFORE"][cal_key][phase]
            a_m = eval_data["AFTER"][cal_key][phase]
            b_s = 0.5 * (b_m["PLCC"] + b_m["SRCC"])
            a_s = 0.5 * (a_m["PLCC"] + a_m["SRCC"])
            lines.append(f"Phase {phase} Final Skor (S) | {b_s:<18.6f} | {a_s:<18.6f} | {a_s - b_s:+.6f}")
        lines.append("-" * 82)
        for m_name in ("MAE", "MSE", "R2", "PLCC", "SRCC"):
            b_avg = float(np.mean([eval_data["BEFORE"][cal_key][p][m_name] for p in (1, 2, 3)]))
            a_avg = float(np.mean([eval_data["AFTER"][cal_key][p][m_name] for p in (1, 2, 3)]))
            lines.append(f"Ortalama {m_name:<15} | {b_avg:<18.6f} | {a_avg:<18.6f} | {a_avg - b_avg:+.6f}")
        b_final = sum(eval_data["BEFORE"][cal_key][p]["PLCC"] + eval_data["BEFORE"][cal_key][p]["SRCC"] for p in (1, 2, 3)) / 6.0
        a_final = sum(eval_data["AFTER"][cal_key][p]["PLCC"] + eval_data["AFTER"][cal_key][p]["SRCC"] for p in (1, 2, 3)) / 6.0
        lines.append(f"{'GENEL FINAL SKOR (S)':<24} | {b_final:<18.6f} | {a_final:<18.6f} | {a_final - b_final:+.6f}")

    report_text = "\n".join(lines)
    logging.info("\n" + report_text)
    with open(os.path.join(args.out_dir, "comparison_before_after_tta.txt"), "w", encoding="utf-8") as f:
        f.write(report_text + "\n")


if __name__ == "__main__":
    main()
