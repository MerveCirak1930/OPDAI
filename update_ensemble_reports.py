import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from scipy.optimize import curve_fit
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import swintransformerv2 as sv2
from datasets import DFGCFrameDataset, DFGCFrameTestDataset, TransformSubset, build_transform
from evaluate_kfold_linear_ensemble import get_train_predictions, get_video_test_dict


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


def build_net():
    return sv2.SwinTransformerV2(image_size=256, in_channels=3, num_classes=1, window_size=16, embed_dim=192, depths=list((2, 2, 18, 2)), num_heads=list((6, 12, 24, 48)))


def metrics_dict(yt, yp):
    return {"MAE": float(mean_absolute_error(yt, yp)), "MSE": float(mean_squared_error(yt, yp)), "R2": float(r2_score(yt, yp)), "PLCC": float(next(iter(pearsonr(yt, yp)))), "SRCC": float(next(iter(spearmanr(yt, yp))))}


def eval_mode(root_dir, kfold_dir, single_ckpt, cal_type, device):
    tf = build_transform(input_size=(256, 256), aug="test")
    ckpts = [single_ckpt] + [os.path.join(kfold_dir, f"fold_{i}_best.pth") for i in range(1, 6)]
    models = []
    for cp in ckpts:
        m = build_net().to(device)
        st = torch.load(cp, map_location=device, weights_only=False)
        sd = st.get("state_dict", st.get("model", st)) if isinstance(st, dict) else st
        m.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}, strict=False)
        models.append(m)

    out = {"with_crop": {}, "without_crop": {}}
    for mk, use_crop in (("with_crop", True), ("without_crop", False)):
        tr_ld = DataLoader(TransformSubset(DFGCFrameDataset(root_dir, "label/train_set.csv", "./crop/train_crop_frame.csv" if use_crop else None, 1.3, 10, None), tf), batch_size=32, shuffle=False, num_workers=4)
        cal_params = []
        for m in models:
            yt_tr, yp_tr = get_train_predictions(m, tr_ld, device)
            cal_params.append(np.polyfit(yp_tr, yt_tr, 1) if cal_type == "linear" else fit_logistic(yp_tr, yt_tr))

        for phase in (1, 2, 3):
            te_ld = DataLoader(TransformSubset(DFGCFrameTestDataset(root_dir, f"label/test_set{phase}.txt", f"./crop/test_set{phase}_crop_frame.csv" if use_crop else None, 1.3, 10), tf, with_path=True), batch_size=32, shuffle=False, num_workers=4)
            df = pd.read_csv(f"label/test_set{phase}.csv")
            te_cal, yt_te = [], []
            for idx_m, m in enumerate(models):
                vd = get_video_test_dict(m, te_ld, device)
                yt_c, yc_c = [], []
                for _, r in df.iterrows():
                    fn = str(r["file"]).strip()
                    if fn in vd:
                        yt_c.append(float(r["mos"]))
                        raw_v = vd[fn]
                        cal_v = cal_params[idx_m][0] * raw_v + cal_params[idx_m][1] if cal_type == "linear" else logistic_5param(np.array([raw_v]), *cal_params[idx_m])[0]
                        yc_c.append(float(np.clip(cal_v, 1.0, 5.0)))
                yt_te = np.array(yt_c, dtype=np.float64)
                te_cal.append(np.array(yc_c, dtype=np.float64))
            out[mk][phase] = {"single": metrics_dict(yt_te, te_cal[0]), "ensemble": metrics_dict(yt_te, np.mean(np.stack(te_cal[1:], axis=0), axis=0))}
    return out


def write_report_and_plot(res, title_main, out_dir, color_ens):
    os.makedirs(out_dir, exist_ok=True)
    lines = ["=" * 89, title_main, "=" * 89]
    for mk, mt in (("with_crop", ">>> With Crop File (Yuz Kirpmali) <<<"), ("without_crop", ">>> Without Crop File (Yuz Kirpmasiz) <<<")):
        lines.append("\n" + mt)
        for p in (1, 2, 3):
            lines.extend([f"\n--- TEST PHASE {p} ---", f"{'Metrik':<18} | {'Tekli Model':<14} | {'5-Fold Ensemble':<15} | {'Fark (Delta)':<14}"])
            for m in ("MAE", "MSE", "R2", "PLCC", "SRCC"):
                vs, ve = res[mk][p]["single"][m], res[mk][p]["ensemble"][m]
                lines.append(f"{m:<18} | {vs:<14.6f} | {ve:<15.6f} | {ve - vs:+.6f}")
        lines.extend(["\n--- 3 FAZ ORTALAMASI (MEAN) ---", f"{'Metrik (Ortalama)':<18} | {'Tekli Model':<14} | {'5-Fold Ensemble':<15} | {'Fark (Delta)':<14}"])
        for m in ("MAE", "MSE", "R2", "PLCC", "SRCC"):
            vs = float(np.mean([res[mk][p]["single"][m] for p in (1, 2, 3)]))
            ve = float(np.mean([res[mk][p]["ensemble"][m] for p in (1, 2, 3)]))
            lines.append(f"{m:<18} | {vs:<14.6f} | {ve:<15.6f} | {ve - vs:+.6f}")
        ss = sum(res[mk][p]["single"]["PLCC"] + res[mk][p]["single"]["SRCC"] for p in (1, 2, 3)) / 6.0
        se = sum(res[mk][p]["ensemble"]["PLCC"] + res[mk][p]["ensemble"]["SRCC"] for p in (1, 2, 3)) / 6.0
        lines.append(f"{'Final Skor (S)':<18} | {ss:<14.6f} | {se:<15.6f} | {se - ss:+.6f}")

    with open(os.path.join(out_dir, "comparison_single_vs_ensemble.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.3), dpi=300)
    w = 0.34; x1 = np.arange(4)
    ms = {m: float(np.mean([res["with_crop"][p]["single"][m] for p in (1, 2, 3)])) for m in ("MAE", "MSE", "R2", "PLCC", "SRCC")}
    me = {m: float(np.mean([res["with_crop"][p]["ensemble"][m] for p in (1, 2, 3)])) for m in ("MAE", "MSE", "R2", "PLCC", "SRCC")}
    ss, se = 0.5 * (ms["PLCC"] + ms["SRCC"]), 0.5 * (me["PLCC"] + me["SRCC"])
    sc1, ec1 = (ms["R2"], ms["PLCC"], ms["SRCC"], ss), (me["R2"], me["PLCC"], me["SRCC"], se)
    ax1.bar(x1 - w/2, sc1, width=w, label="Tekli Model (sota.pth)", color="#5D6D7E", edgecolor="black")
    ax1.bar(x1 + w/2, ec1, width=w, label="5-Fold Ensemble", color=color_ens, edgecolor="black")
    ax1.set_ylim(0.70, 0.92); ax1.set_xticks(x1); ax1.set_xticklabels(("R2", "PLCC", "SRCC", "Final Skor (S)"), fontweight="bold")
    ax1.set_title("Korelasyon ve Aciklayicilik (Yuksek = Iyi)", fontweight="bold"); ax1.grid(axis="y", linestyle="--", alpha=0.4); ax1.legend()
    for i in range(4):
        ax1.text(x1[i] - w/2, sc1[i] + 0.004, f"{sc1[i]:.4f}", ha="center", fontsize=8.5, fontweight="bold")
        ax1.text(x1[i] + w/2, ec1[i] + 0.004, f"{ec1[i]:.4f}", ha="center", fontsize=8.5, fontweight="bold")
    x2 = np.arange(2); sc2, ec2 = (ms["MAE"], ms["MSE"]), (me["MAE"], me["MSE"])
    ax2.bar(x2 - w/2, sc2, width=w, label="Tekli Model (sota.pth)", color="#5D6D7E", edgecolor="black")
    ax2.bar(x2 + w/2, ec2, width=w, label="5-Fold Ensemble", color=color_ens, edgecolor="black")
    ax2.set_ylim(0.0, 0.40); ax2.set_xticks(x2); ax2.set_xticklabels(("MAE", "MSE"), fontweight="bold")
    ax2.set_title("Hata Metrikleri (Dusuk = Iyi)", fontweight="bold"); ax2.grid(axis="y", linestyle="--", alpha=0.4); ax2.legend()
    for i in range(2):
        ax2.text(x2[i] - w/2, sc2[i] + 0.008, f"{sc2[i]:.4f}", ha="center", fontsize=8.5, fontweight="bold")
        ax2.text(x2[i] + w/2, ec2[i] + 0.008, f"{ec2[i]:.4f}", ha="center", fontsize=8.5, fontweight="bold")
    plt.suptitle(title_main + " (With Crop — 3 Faz Ortalamasi)", fontweight="bold", fontsize=12)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "comparison_single_vs_ensemble.png"), dpi=300, bbox_inches="tight"); plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = "/mnt/data_storage/commons/Merve/DFGC2022_Dataset"
    r_lin = eval_mode(root, "./weights/kfold_5", "./weights/finetuned_200ep/sota.pth", "linear", device)
    write_report_and_plot(r_lin, "TEKLI MODEL (SOTA.PTH) VS. 5-FOLD LINEER ENSEMBLE DIS TEST KARSILASTIRMASI", "pred/kfold_linear_ensemble_results", "#2CA02C")
    r_log = eval_mode(root, "./weights/kfold_5_logistic", "./weights/finetuned_200ep/sota.pth", "logistic", device)
    write_report_and_plot(r_log, "TEKLI MODEL (SOTA.PTH) VS. 5-FOLD LOJISTIK ENSEMBLE DIS TEST KARSILASTIRMASI", "pred/kfold_logistic_ensemble_results", "#16A085")


if __name__ == "__main__":
    main()
