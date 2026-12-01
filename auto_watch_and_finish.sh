#!/usr/bin/env bash
set -u
cd ~/Projelerim/OPDAI
source venv/bin/activate

LOG="weights/kfold_5_logistic/auto_finish.log"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Izleyici guncellendi (Yalnizca GPU 0 kullanilacak). Egitimlerin bitmesi bekleniyor..." | tee -a "$LOG"

while true; do
    if [ -f "weights/kfold_5_logistic/kfold_metrics_folds_1_2.json" ] && \
       [ -f "weights/kfold_5_logistic/kfold_metrics_folds_3_4.json" ] && \
       ! ps -p 1255482 > /dev/null 2>&1 && \
       ! ps -p 1255485 > /dev/null 2>&1; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] TUM EGITIMLER TAMAMLANDI! GPU 0 uzerinde kapanis ve ablasyon islemleri baslatiliyor..." | tee -a "$LOG"
        break
    fi
    sleep 60
done

sleep 10

echo "[$(date '+%Y-%m-%d %H:%M:%S')] 1/7: merge_and_plot_kfold_logistic.py..." | tee -a "$LOG"
python -u merge_and_plot_kfold_logistic.py >> "$LOG" 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S')] 2/7: compare_linear_vs_logistic_all.py..." | tee -a "$LOG"
python -u compare_linear_vs_logistic_all.py >> "$LOG" 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S')] 3/7: evaluate_logistic_calibration.py (GPU 0)..." | tee -a "$LOG"
CUDA_VISIBLE_DEVICES=0 python -u evaluate_logistic_calibration.py \
  --root_dir /mnt/data_storage/commons/Merve/DFGC2022_Dataset \
  --ckpt ./weights/finetuned_200ep/sota.pth \
  --batch_size 30 >> "$LOG" 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S')] 4/7: evaluate_kfold_logistic_ensemble.py (GPU 0)..." | tee -a "$LOG"
CUDA_VISIBLE_DEVICES=0 python -u evaluate_kfold_logistic_ensemble.py \
  --root_dir /mnt/data_storage/commons/Merve/DFGC2022_Dataset \
  --batch_size 30 >> "$LOG" 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S')] 5/7: Ablasyon - Single Model (GPU 0)..." | tee -a "$LOG"
  --root_dir /mnt/data_storage/commons/Merve/DFGC2022_Dataset \
  --ckpt ./weights/finetuned_200ep/sota.pth \
  --mode single --batch_size 30 >> "$LOG" 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S')] 6/7: Ablasyon - Linear Ensemble (GPU 0)..." | tee -a "$LOG"
  --root_dir /mnt/data_storage/commons/Merve/DFGC2022_Dataset \
  --mode linear_ensemble --batch_size 30 >> "$LOG" 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S')] 7/7: Ablasyon - Logistic Ensemble (GPU 0)..." | tee -a "$LOG"
  --root_dir /mnt/data_storage/commons/Merve/DFGC2022_Dataset \
  --mode logistic_ensemble --batch_size 30 >> "$LOG" 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S')] GitHub yedeklemesi yapiliyor..." | tee -a "$LOG"
git add auto_watch_and_finish.sh >> "$LOG" 2>&1
git add -f weights/kfold_5_logistic/*.json weights/kfold_5_logistic/*.txt weights/kfold_5_logistic/plots/*.png \
  pred/logistic_calibration_test_results/* pred/kfold_logistic_ensemble_results/* \
  pred/linear_vs_logistic_comparison/* pred/inference_ablation_results/* >> "$LOG" 2>&1
git commit -m "Otomatik kapanis: Lojistik ciktilar ve 3-kare/TTA ablasyon analizleri eklendi" >> "$LOG" 2>&1
git push >> "$LOG" 2>&1

echo "[$(date '+%Y-%m-%d %H:%M:%S')] TUM ISLEMLER BASARIYLA TAMAMLANDI!" | tee -a "$LOG"
