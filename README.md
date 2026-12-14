# DFGC-VRA (OPDAI 1st Place Solution) — Makale Optimizasyonu, 5-Fold & 10-Fold CV Benchmark

Bu depo, **DFGC-2023 Video Realism Assessment (DFGC-VRA)** yarışması birincisi OPDAI çözümünün makaledeki tüm eğitim/çıkarım optimizasyonlarının uygulandığı **`opdai-makale-optimizasyonu`** dalını içerir. Bu dalda **Tekli Eğitim**, **5-Fold Cross-Validation**, **10-Fold Cross-Validation**, **3-Kare + Test-Time Augmentation (TTA)** ve **Lineer / 4-Parametreli Lojistik (4PL) Kalibrasyon** sonuçları kapsamlı olarak karşılaştırılmıştır.

---

## 1. Optimizasyon ve Mimari Yenilikler

* **Omurga ve Eğitim Takvimi:** `Swin Transformer V2 (384×384)` mimarisi üzerine makalede belirtilen **WarmupCosineSchedule** öğrenme oranı planlayıcısı ve yüz kırpma (*With Crop*) ön işlemesi entegre edilmiştir.
* **Kayıp Fonksiyonu:** `NormInNorm + KL Divergence` birleşik sıralama kaybı.
* **Çoklu Çapraz Doğrulama (Single, 5-Fold & 10-Fold CV):** Model varyansını düşürmek ve genelleme başarımını artırmak amacıyla **Tekli**, **5-Fold** ve **10-Fold** topluluk modelleri eğitilmiştir.
* **Çıkarım ve Kalibrasyon Pipeline'ı:**
  * **3K + TTA:** Video başına 3 anahtar kare ve yatay çevirme (*Horizontal Flip*) TTA birleşimi.
  * **4PL Lojistik & Lineer Kalibrasyon:** Dış test fazlarına (`Phase 1`, `Phase 2`, `Phase 3`) aktarılan kalibrasyon parametreleri.
  * **Yüz Kırpma Ablasyonu (*With Crop vs. Without Crop*):** Yüz bölgesine odaklanmanın model başarımı üzerindeki kritik etkisi doğrulanmıştır.

---

## 2. Deneysel Sonuçlar (`Final Skor S`)

Yarışma değerlendirme metriği:
$$S = \frac{\text{PLCC}_1 + \text{SRCC}_1 + \text{PLCC}_2 + \text{SRCC}_2 + \text{PLCC}_3 + \text{SRCC}_3}{6}$$

### A. Ana Karşılaştırma Tablosu (3 Faz Ortalaması — With Crop, 3K+TTA)

| Deney / Topluluk Yapısı | Avg MAE (↓) | Avg MSE (↓) | Avg R² (↑) | Avg PLCC (↑) | Avg SRCC (↑) | Final Skor (S) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **OPDAI Opt — Tekli Model (Lojistik Kal.)** | 0.3118 | 0.1575 | 0.7479 | 0.8843 | 0.8612 | **0.8728** |
| **OPDAI Opt — 5-Fold Ensemble (Lojistik Kal.)** | **0.3092** | **0.1544** | **0.7514** | **0.8928** | **0.8658** | **0.8793** |
| **Ablasyon: Without Crop (5-Fold Ens)** | 0.5581 | 0.4688 | 0.2718 | 0.5681 | 0.5230 | **0.5455** |

### B. Faz Bazlı (`Phase 1`, `Phase 2`, `Phase 3`) Performans Dağılımı (5-Fold Lojistik Ensemble)

| Test Fazı | Video Sayısı | MAE (↓) | MSE (↓) | R² (↑) | PLCC (↑) | SRCC (↑) | Faz Skoru |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 1 (`test_set1`)** | 300 | 0.3574 | 0.1865 | 0.6554 | 0.8417 | 0.8140 | **0.8278** |
| **Phase 2 (`test_set2`)** | 280 | 0.2206 | 0.0904 | 0.8830 | 0.9431 | 0.9262 | **0.9347** |
| **Phase 3 (`test_set3`)** | 120 | 0.3497 | 0.1865 | 0.7157 | 0.8936 | 0.8573 | **0.8754** |
| **Genel Ortalama (Mean)** | **700** | **0.3092** | **0.1544** | **0.7514** | **0.8928** | **0.8658** | **0.8793** |

---

### C. Orijinal Yarışma Skoru ile Farkın Teknik Nedenleri

Orijinal OPDAI yarışma raporunda paylaşılan liderlik tablosu skoru (~**0.892+**) ile bu çalışmada yalnızca resmi veri seti üzerinde elde edilen **0.8793** (5-Fold Lojistik Ensemble + 3K TTA) skoru arasındaki farkın temel nedenleri şunlardır:

1. **Harici / Özel Eğitim Verilerinin Yokluğu:** Yarışma sırasında dereceye giren ekiplerin kullandığı ek veri artırma havuzları ve harici görüntü/video kalite değerlendirme (IQA/VQA) veri setleri açık kaynak olarak paylaşılmamıştır. Bu çalışmada tüm modeller **yalnızca yarışmanın 700 videoluk resmi eğitim seti** ile eğitilmiştir.
2. **Çoklu Omurga (Multi-Backbone) Yerine Tek Omurga (`Swin-V2`) Kullanımı:** Orijinal yarışma çözümündeki farklı ölçek ve mimarilere sahip çoklu model toplulukları yerine, hesaplama verimliliği ve adil mimari kıyaslama amacıyla tek bir **Swin Transformer V2** omurgası üzerinde K-Fold çapraz doğrulama uygulanmıştır.
3. **Çerçeve Dönüşümü (MindSpore → PyTorch) ve Hiperparametre Farklılıkları:** Orijinal MindSpore dağıtık eğitim ortamındaki batch istatistikleri, ağırlık başlatma (initialization) ve ön eğitim (pre-training) kontrol noktalarının birebir kamuya açık olmaması nedeniyle oluşan küçük optimizasyon farkları, **4PL Lojistik Kalibrasyon** ve **3K + TTA** stratejileriyle büyük ölçüde telafi edilmiştir.

---

## 3. Proje Dizin Yapısı (`opdai-makale-optimizasyonu`)

```text
├── configs/                # WarmupCosineSchedule ve eğitim/test hiperparametreleri
├── models/                 # PyTorch Swin-V2 mimari dosyaları
├── loss/                   # NormInNorm + KL Divergence kayıp fonksiyonları
├── datasets/               # Yüz kırpma ve veri artırma (Augmentation) yükleyicileri
├── pred/                   # Tekli, 5-Fold, 10-Fold, Lineer/Lojistik kalibrasyon raporları ve 300 DPI grafikler
├── train.py                # Tekli ve K-Fold eğitim hattı
├── test.py                 # 3K + TTA çıkarım betiği
├── README.md               # Makale optimizasyonu dokümantasyonu ve deneysel sonuçlar
└── requirements.txt        # Python paket gereksinimleri
```

---

## 4. Kurulum ve Kullanım

### Ortam Kurulumu
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Eğitim ve Değerlendirme
```bash
# Eğitim başlatma:
python train.py

# 3K + TTA çıkarım ve kalibrasyon değerlendirmesi:
python test.py
```
