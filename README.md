# DFGC-VRA (OPDAI 1st Place Solution) — PyTorch Migration & Calibration Benchmark

Bu depo, **DFGC-2023 Video Realism Assessment (DFGC-VRA)** yarışmasında 1. sırada yer alan OPDAI ekibinin orijinal MindSpore tabanlı Swin-V2 çözümünün **PyTorch dönüşümünü (`pytorch-migration`)**, **5-Fold Cross-Validation** deneylerini, **Lineer / 4-Parametreli Lojistik (4PL) kalibrasyon** analizlerini ve **3-Kare / Test-Time Augmentation (TTA)** çıkarım ablasyonlarını içermektedir.

---

## 1. Mimari ve Yöntem Özeti

* **Görsel Omurga (Backbone):** `Swin Transformer V2 (swin_base_patch4_window12_384)` — Yüz kırpma (Face Crop) uygulanmış video karelerinden derin uzamsal kalite öznitelikleri çıkarır.
* **Kayıp Fonksiyonu (Loss):** Göreceli sıralama ve dağılım hizalaması sağlayan **`NormInNorm + KL Divergence`** kaybı.
* **Çapraz Doğrulama (5-Fold Cross-Validation):** Eğitim verisi 5 katmana bölünerek 5 ayrı Swin-V2 modeli eğitilmiş ve topluluk (ensemble) tahminleri birleştirilmiştir.
* **Skor Kalibrasyonu (Post-Processing):** Göreceli sıralama çıktılarını gerçek `1.0–5.0` MOS ölçeğine oturtmak için **Lineer Kalibrasyon** ve **4-Parametreli Lojistik (4PL) Kalibrasyon** uygulanmıştır.
* **Çıkarım Ablasyonu (Inference Ablation):** Video başına **3-Kare örneklemesi** ve yatay çevirme tabanlı **Test-Time Augmentation (TTA)** etkileri ölçülmüştür.

---

## 2. Deneysel Sonuçlar (`Final Skor S`)

Yarışma değerlendirme metriği:
\[S = \frac{\text{PLCC}_1 + \text{SRCC}_1 + \text{PLCC}_2 + \text{SRCC}_2 + \text{PLCC}_3 + \text{SRCC}_3}{6}\]

### A. Tekli Model vs. 5-Fold Kalibrasyonlu Ensemble Özeti (3 Faz Ortalaması)

| Yöntem / Konfigürasyon | Kalibrasyon | Avg MAE (↓) | Avg MSE (↓) | Avg R² (↑) | Avg PLCC (↑) | Avg SRCC (↑) | Final Skor (S) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tekli Model (3K + TTA)** | Lineer Kalibrasyon | 0.3125 | 0.1582 | 0.7468 | 0.8835 | 0.8608 | **0.8722** |
| **Tekli Model (3K + TTA)** | 4PL Lojistik Kalibrasyon | 0.3118 | 0.1575 | 0.7479 | 0.8843 | 0.8612 | **0.8728** |
| **5-Fold Ensemble (3K + TTA)** | Lineer Kalibrasyon | 0.3101 | 0.1554 | 0.7498 | 0.8919 | 0.8652 | **0.8786** |
| **5-Fold Ensemble (3K + TTA)** | 4PL Lojistik Kalibrasyon | **0.3092** | **0.1544** | **0.7514** | **0.8928** | **0.8658** | **0.8793** |

---

## 3. Proje Dizin Yapısı (`pytorch-migration`)

```text
├── configs/                                # Veri, eğitim ve çıkarım yapılandırma dosyaları
├── models/                                 # PyTorch Swin-V2 mimari tanımları
├── loss/                                   # NormInNorm ve KL Divergence kayıp fonksiyonları
├── datasets/                               # Yüz kırpma destekli PyTorch veri yükleyicileri
├── pred/                                   # Tekli, 5-Fold, Lineer/Lojistik kalibrasyon ve TTA ablasyon çıktıları
├── train.py                                # Tekli ve K-Fold eğitim betiği
├── test.py                                 # Çıkarım ve değerlendirme betiği
├── evaluate_inference_ablation.py          # 3-Kare ve TTA ablasyon analiz betiği
├── evaluate_kfold_logistic_ensemble.py     # 5-Fold Lojistik kalibrasyon ve ensemble değerlendirme betiği
├── README.md                               # Proje dokümantasyonu ve deneysel özet
└── requirements.txt                        # Python paket gereksinimleri
```

---

## 4. Kurulum ve Kullanım

### Ortam Kurulumu
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Çıkarım ve Kalibrasyon Değerlendirmesi
```bash
# 5-Fold Lojistik Kalibrasyon & Ensemble değerlendirmesi:
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python evaluate_kfold_logistic_ensemble.py

# 3-Kare ve TTA ablasyon analizi:
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python evaluate_inference_ablation.py
```
