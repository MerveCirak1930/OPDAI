import os, re, json, shutil, argparse
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
torch.set_num_threads(2)

from train_opdai_optimized import (
    set_seed, build_video_entries, VideoEvalDataset, build_network,
    predict_video_eval, predict_test_set, fit_logistic, logistic_5param, calc_metrics
)
from datasets import build_transform, DFGCFrameTestDataset, TransformSubset


def write_kfold_summary(metrics_list, mode_key, title, out_txt):
    keys = ("MAE", "MSE", "R2", "PLCC", "SRCC")
    hdr = f"{'Fold':<8}|{'Ep':<5}|{'MAE':<8}|{'MSE':<8}|{'R2':<8}|{'PLCC':<8}|{'SRCC':<8}|{'S':<8}"
    lines = ["=" * 72, title, "=" * 72, hdr, "-" * 72]
    vals = {k: [] for k in keys}
    s_list = []
    for d in metrics_list:
        m = d[mode_key]
        sv = 0.5 * (m["PLCC"] + m["SRCC"])
        s_list.append(sv)
        for k in keys:
            vals[k].append(m[k])
        lines.append(
            f"Fold {d['fold']:<3}|{d['best_epoch']:<5}|{m['MAE']:<8.4f}|{m['MSE']:<8.4f}|"
            f"{m['R2']:<8.4f}|{m['PLCC']:<8.4f}|{m['SRCC']:<8.4f}|{sv:<8.4f}"
        )
    lines.append("-" * 72)
    lines.append(
        f"{'MEAN':<8}|{'-':<5}|{np.mean(vals['MAE']):<8.4f}|{np.mean(vals['MSE']):<8.4f}|"
        f"{np.mean(vals['R2']):<8.4f}|{np.mean(vals['PLCC']):<8.4f}|"
        f"{np.mean(vals['SRCC']):<8.4f}|{np.mean(s_list):<8.4f}"
    )
    lines.append(
        f"{'STD':<8}|{'-':<5}|{np.std(vals['MAE']):<8.4f}|{np.std(vals['MSE']):<8.4f}|"
        f"{np.std(vals['R2']):<8.4f}|{np.std(vals['PLCC']):<8.4f}|"
        f"{np.std(vals['SRCC']):<8.4f}|{np.std(s_list):<8.4f}"
    )
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def plot_kfold_charts(lin_dir, log_dir, metrics_list, k_total):
    pat = re.compile(
        r"Epoch\s+(\d+)/\d+\s+\|\s+Loss:\s+([\d.]+)\s+\|\s+"
        r"Val PLCC:\s+([-\d.]+)\s+\|\s+Val SRCC:\s+([-\d.]+)\s+\|\s+Val S:\s+([-\d.]+)"
    )
    for tdir, mk, cm in ((lin_dir, "linear", "#2980B9"), (log_dir, "logistic", "#16A085")):
        pdir = os.path.join(tdir, "plots")
        os.makedirs(pdir, exist_ok=True)
        folds = [f"F{d['fold']}" for d in metrics_list]
        svs = [0.5 * (d[mk]["PLCC"] + d[mk]["SRCC"]) for d in metrics_list]
        plccs = [d[mk]["PLCC"] for d in metrics_list]
        srccs = [d[mk]["SRCC"] for d in metrics_list]
        maes = [d[mk]["MAE"] for d in metrics_list]

        fig, ax = plt.subplots(figsize=(10, 4.8), dpi=300)
        x = np.arange(len(folds)); w = 0.26
        ax.bar(x - w, plccs, w, label="PLCC", color="#1F77B4", edgecolor="black")
        ax.bar(x, srccs, w, label="SRCC", color="#2CA02C", edgecolor="black")
        ax.bar(x + w, svs, w, label="Final S", color=cm, edgecolor="black")
        ax.axhline(float(np.mean(svs)), color="#C0392B", linestyle="--", label=f"Mean S ({np.mean(svs):.4f})")
        ax.set_ylim(0.75, 0.96); ax.set_xticks(x); ax.set_xticklabels(folds, fontweight="bold")
        ax.set_title(f"{k_total}-Fold CV Korelasyon ({mk.upper()})", fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4); ax.legend()
        plt.tight_layout(); plt.savefig(os.path.join(pdir, "fig1_correlation_bars.png"), dpi=300); plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4.5), dpi=300)
        ax.bar(folds, maes, color="#E67E22", edgecolor="black", width=0.5)
        ax.axhline(float(np.mean(maes)), color="#2C3E50", linestyle="--", label=f"Mean MAE ({np.mean(maes):.4f})")
        ax.set_title(f"{k_total}-Fold CV MAE ({mk.upper()})", fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4); ax.legend()
        plt.tight_layout(); plt.savefig(os.path.join(pdir, "fig2_error_bars.png"), dpi=300); plt.close(fig)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
        for d in metrics_list:
            fi = d["fold"]
            lp = os.path.join(lin_dir, f"fold_{fi}", f"train_fold_{fi}.log")
            eps, lss, vs = [], [], []
            with open(lp, "r", encoding="utf-8") as f:
                for line in f:
                    m = pat.search(line)
                    if m:
                        eps.append(int(m.group(1))); lss.append(float(m.group(2))); vs.append(float(m.group(5)))
            ax1.plot(eps, lss, linewidth=1.2, label=f"F{fi}")
            ax2.plot(eps, vs, linewidth=1.2, label=f"F{fi}")
        ax1.set_title("Loss Egrileri", fontweight="bold"); ax1.grid(True, linestyle="--", alpha=0.4); ax1.legend(fontsize=8)
        ax2.set_title("Val S Egrileri", fontweight="bold"); ax2.grid(True, linestyle="--", alpha=0.4); ax2.legend(fontsize=8)
        plt.tight_layout(); plt.savefig(os.path.join(pdir, "fig3_training_curves.png"), dpi=300); plt.close(fig)


def eval_external_ensemble(k_total, lin_dir, single_ckpt, root_dir, device):
    clean_tf = build_transform(input_size=(256, 256), aug="test")
    vids = build_video_entries(root_dir, "label/train_set.csv", "./crop/train_crop_frame.csv")
    tr_ld = DataLoader(VideoEvalDataset(vids, clean_tf, 1.3), batch_size=32, shuffle=False, num_workers=2)

    ckpts = [single_ckpt] + [os.path.join(lin_dir, f"fold_{i}_best.pth") for i in range(1, k_total + 1)]
    models = []
    for cp in ckpts:
        m = build_network((256, 256)).to(device)
        st = torch.load(cp, map_location=device, weights_only=False)
        m.load_state_dict(st["state_dict"])
        models.append(m)

    lin_p, log_p = [], []
    for m in models:
        yt_tr, yp_tr = predict_video_eval(m, tr_ld, device, use_tta=True)
        lin_p.append(np.polyfit(yp_tr, yt_tr, deg=1))
        log_p.append(fit_logistic(yp_tr, yt_tr))

    def test_collate(batch):
        return torch.stack([next(iter(it)) for it in batch], dim=0), [tuple(it)[-1] for it in batch]

    res = {"LIN": {"with_crop": {}, "without_crop": {}}, "LOG": {"with_crop": {}, "without_crop": {}}}
    for mk, uc in (("with_crop", True), ("without_crop", False)):
        for p in (1, 2, 3):
            cc = f"./crop/test_set{p}_crop_frame.csv" if uc else None
            gen = DFGCFrameTestDataset(root_dir, f"label/test_set{p}.txt", cc, 1.3, [0.25, 0.50, 0.75])
            ld = DataLoader(TransformSubset(gen, clean_tf, with_path=True), batch_size=32, shuffle=False, num_workers=2, collate_fn=test_collate)
            yt_te = None; cl, cg = [], []
            for idx_m, m in enumerate(models):
                yt, yr = predict_test_set(m, ld, f"label/test_set{p}.csv", device, use_tta=True)
                yt_te = yt; a, b = lin_p[idx_m]
                cl.append(np.clip(a * yr + b, 1.0, 5.0))
                cg.append(np.clip(logistic_5param(yr, *log_p[idx_m]), 1.0, 5.0))
            res["LIN"][mk][p] = {"single": calc_metrics(yt_te, cl[0]), "ensemble": calc_metrics(yt_te, np.mean(np.stack(cl[1:], axis=0), axis=0))}
            res["LOG"][mk][p] = {"single": calc_metrics(yt_te, cg[0]), "ensemble": calc_metrics(yt_te, np.mean(np.stack(cg[1:], axis=0), axis=0))}
    return res


def write_ens_report(dd, title_main, out_dir, k_total, c_ens):
    os.makedirs(out_dir, exist_ok=True)
    lines = ["=" * 82, title_main, "=" * 82]
    for mk, mt in (("with_crop", ">>> With Crop (3K+TTA) <<<"), ("without_crop", ">>> Without Crop (3K+TTA) <<<")):
        lines.append("\n" + mt)
        for p in (1, 2, 3):
            lines.extend([f"\n--- TEST PHASE {p} ---", f"{'Metrik':<16}|{'Tekli':<13}|{f'{k_total}-Fold Ens':<14}|{'Fark':<12}"])
            for m in ("MAE", "MSE", "R2", "PLCC", "SRCC"):
                vs, ve = dd[mk][p]["single"][m], dd[mk][p]["ensemble"][m]
                lines.append(f"{m:<16}|{vs:<13.6f}|{ve:<14.6f}|{ve - vs:+.6f}")
        lines.extend(["\n--- 3 FAZ ORTALAMASI (MEAN) ---", f"{'Metrik':<16}|{'Tekli':<13}|{f'{k_total}-Fold Ens':<14}|{'Fark':<12}"])
        for m in ("MAE", "MSE", "R2", "PLCC", "SRCC"):
            vs = float(np.mean([dd[mk][p]["single"][m] for p in (1, 2, 3)]))
            ve = float(np.mean([dd[mk][p]["ensemble"][m] for p in (1, 2, 3)]))
            lines.append(f"{m:<16}|{vs:<13.6f}|{ve:<14.6f}|{ve - vs:+.6f}")
        ss = sum(dd[mk][p]["single"]["PLCC"] + dd[mk][p]["single"]["SRCC"] for p in (1, 2, 3)) / 6.0
        se = sum(dd[mk][p]["ensemble"]["PLCC"] + dd[mk][p]["ensemble"]["SRCC"] for p in (1, 2, 3)) / 6.0
        lines.append(f"{'Final Skor (S)':<16}|{ss:<13.6f}|{se:<14.6f}|{se - ss:+.6f}")
    with open(os.path.join(out_dir, "comparison_single_vs_ensemble.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    w = 0.34; x1 = np.arange(4)
    ms = {m: float(np.mean([dd["with_crop"][p]["single"][m] for p in (1, 2, 3)])) for m in ("MAE", "MSE", "R2", "PLCC", "SRCC")}
    me = {m: float(np.mean([dd["with_crop"][p]["ensemble"][m] for p in (1, 2, 3)])) for m in ("MAE", "MSE", "R2", "PLCC", "SRCC")}
    ss, se = 0.5 * (ms["PLCC"] + ms["SRCC"]), 0.5 * (me["PLCC"] + me["SRCC"])
    sc1, ec1 = (ms["R2"], ms["PLCC"], ms["SRCC"], ss), (me["R2"], me["PLCC"], me["SRCC"], se)
    ax1.bar(x1 - w/2, sc1, width=w, label="Tekli", color="#5D6D7E", edgecolor="black")
    ax1.bar(x1 + w/2, ec1, width=w, label=f"{k_total}-Fold Ens", color=c_ens, edgecolor="black")
    ax1.set_ylim(0.70, 0.94); ax1.set_xticks(x1); ax1.set_xticklabels(("R2", "PLCC", "SRCC", "Final S"), fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4); ax1.legend()
    for i in range(4):
        ax1.text(x1[i] - w/2, sc1[i] + 0.004, f"{sc1[i]:.4f}", ha="center", fontsize=8.5, fontweight="bold")
        ax1.text(x1[i] + w/2, ec1[i] + 0.004, f"{ec1[i]:.4f}", ha="center", fontsize=8.5, fontweight="bold")
    x2 = np.arange(2); sc2, ec2 = (ms["MAE"], ms["MSE"]), (me["MAE"], me["MSE"])
    ax2.bar(x2 - w/2, sc2, width=w, label="Tekli", color="#5D6D7E", edgecolor="black")
    ax2.bar(x2 + w/2, ec2, width=w, label=f"{k_total}-Fold Ens", color=c_ens, edgecolor="black")
    ax2.set_ylim(0.0, 0.40); ax2.set_xticks(x2); ax2.set_xticklabels(("MAE", "MSE"), fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4); ax2.legend()
    for i in range(2):
        ax2.text(x2[i] - w/2, sc2[i] + 0.008, f"{sc2[i]:.4f}", ha="center", fontsize=8.5, fontweight="bold")
        ax2.text(x2[i] + w/2, ec2[i] + 0.008, f"{ec2[i]:.4f}", ha="center", fontsize=8.5, fontweight="bold")
    plt.suptitle(title_main + " (With Crop)", fontweight="bold", fontsize=11)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "comparison_single_vs_ensemble.png"), dpi=300, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k_total", type=int, required=True)
    ap.add_argument("--root_dir", type=str, default="/mnt/data_storage/commons/Merve/DFGC2022_Dataset")
    args = ap.parse_args()

    set_seed(42); k = args.k_total
    lin_dir = f"./weights/opdai_opt_kfold_{k}_lineer_calibration"
    log_dir = f"./weights/opdai_opt_kfold_{k}_logistic_calibration"
    os.makedirs(log_dir, exist_ok=True)

    mlist = []
    for i in range(1, k + 1):
        mp = os.path.join(lin_dir, f"fold_{i}", f"fold_{i}_metrics.json")
        with open(mp, "r", encoding="utf-8") as f:
            mlist.append(json.load(f))
        os.makedirs(os.path.join(log_dir, f"fold_{i}"), exist_ok=True)
        shutil.copy2(mp, os.path.join(log_dir, f"fold_{i}", f"fold_{i}_metrics.json"))

    for td, mk, lbl in ((lin_dir, "linear", "LINEER"), (log_dir, "logistic", "LOJISTIK")):
        write_kfold_summary(mlist, "raw", f"OPDAI OPT {k}-FOLD CV RAW OZET", os.path.join(td, "raw_summary.txt"))
        write_kfold_summary(mlist, mk, f"OPDAI OPT {k}-FOLD CV {lbl} OZET", os.path.join(td, "calibrated_summary.txt"))
        with open(os.path.join(td, "kfold_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(mlist, f, indent=2)

    plot_kfold_charts(lin_dir, log_dir, mlist, k)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ens = eval_external_ensemble(k, lin_dir, "./weights/opdai_optimized/sota_opdai_opt.pth", args.root_dir, device)

    pt = "kfold" if k == 5 else "kfold10"
    out_lin = f"pred/opdai_opt_{pt}_lineer_calibration_ensemble_results"
    out_log = f"pred/opdai_opt_{pt}_logistic_calibration_ensemble_results"
    out_cmp = f"pred/opdai_opt_{pt}_lineer_vs_logistic_calibration"
    os.makedirs(out_cmp, exist_ok=True)

    write_ens_report(ens["LIN"], f"OPDAI OPT TEKLI VS {k}-FOLD LINEER ENSEMBLE", out_lin, k, "#2CA02C")
    write_ens_report(ens["LOG"], f"OPDAI OPT TEKLI VS {k}-FOLD LOJISTIK ENSEMBLE", out_log, k, "#16A085")

    sl = sum(ens["LIN"]["with_crop"][p]["ensemble"]["PLCC"] + ens["LIN"]["with_crop"][p]["ensemble"]["SRCC"] for p in (1, 2, 3)) / 6.0
    sg = sum(ens["LOG"]["with_crop"][p]["ensemble"]["PLCC"] + ens["LOG"]["with_crop"][p]["ensemble"]["SRCC"] for p in (1, 2, 3)) / 6.0
    ct = f"OPDAI OPT {k}-FOLD LINEER VS LOJISTIK (3K+TTA)\nLineer S   : {sl:.6f}\nLojistik S : {sg:.6f}\nFark       : {sg - sl:+.6f}\n"
    with open(os.path.join(out_cmp, f"{pt}_lineer_vs_logistic.txt"), "w", encoding="utf-8") as f:
        f.write(ct)
    print(ct)


if __name__ == "__main__":
    main()
