#!/usr/bin/env bash
set -e
cd ~/Projelerim/OPDAI
source venv/bin/activate

echo "=== ASAMA 2: VIDEO-BAZLI 10-FOLD CV BASLIYOR ($(date)) ==="
CUDA_VISIBLE_DEVICES=1 taskset -c 0-5 nice -n 10 python -u train_opdai_opt_kfold.py \
  --k_total 10 --folds 1,2,3,4,5 --base_dir ./weights/opdai_opt_kfold_10_lineer_calibration > kfold10_gpu1.log 2>&1 &
PID3=$!

CUDA_VISIBLE_DEVICES=2 taskset -c 6-11 nice -n 10 python -u train_opdai_opt_kfold.py \
  --k_total 10 --folds 6,7,8,9,10 --base_dir ./weights/opdai_opt_kfold_10_lineer_calibration > kfold10_gpu2.log 2>&1 &
PID4=$!

wait $PID3 $PID4
echo "=== 10-FOLD EGITIMI TAMAMLANDI, OZETLER VE DIS TESTLER URETILIYOR ($(date)) ==="
CUDA_VISIBLE_DEVICES=1 taskset -c 0-5 nice -n 10 python -u finalize_opdai_opt_kfold.py --k_total 10

git add run_opdai_opt_kfold10_only.sh
git add -f weights/opdai_opt_kfold_10_lineer_calibration/*.txt weights/opdai_opt_kfold_10_lineer_calibration/*.json weights/opdai_opt_kfold_10_lineer_calibration/plots/*
git add -f weights/opdai_opt_kfold_10_logistic_calibration/*.txt weights/opdai_opt_kfold_10_logistic_calibration/*.json weights/opdai_opt_kfold_10_logistic_calibration/plots/*
git add -f pred/opdai_opt_kfold10_lineer_calibration_ensemble_results/* pred/opdai_opt_kfold10_logistic_calibration_ensemble_results/* pred/opdai_opt_kfold10_lineer_vs_logistic_calibration/*
git commit -m "OPDAI Opt 10-Fold CV (Lineer & Lojistik Kalibrasyon + 3K TTA Dis Test Ensemble) tamamlandi"
git pull --rebase origin opdai-makale-optimizasyonu
git push origin opdai-makale-optimizasyonu
echo "=== TUM 10-FOLD ISLEMLERI BASARIYLA TAMAMLANDI! ($(date)) ==="
