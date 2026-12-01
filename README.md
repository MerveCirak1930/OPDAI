# 3. Dal: `opdai-makale-optimizasyonu` (OPDAI Makale Protokolü — Tekli Eğitim ve 3-Kare + TTA Test Çıkarımı)

Bu dal (`opdai-makale-optimizasyonu`), NetEase OPDAI ekibinin DFGC-VRA makalesinde (Bölüm 7.1) tarif ettiği tekli model eğitim ve test çıkarım protokolünü birebir uygular.

## 3 Dallı Depo Yapısı
1. **`main`**: Organizatörlerin MindSpore açık kaynak benchmark kodu (`0.8578`).
2. **`pytorch-migration`**: MindSpore -> PyTorch geçişi, Lineer/Lojistik 5-Fold CV ve Ensemble taban kodu (`S = 0.857034`, `10 kare` taban çıkarım).
3. **`opdai-makale-optimizasyonu`** *(Bu Dal)*:
   - **Tekli Eğitim (Video Düzeyinde Bölme):** 700 eğitim videosu video düzeyinde rastgele `600 eğitim / 100 doğrulama videosu` olarak bölünür (K-Fold içermez).
   - **Epoch Başına 1 Rastgele Kare:** Her eğitim epoch'unda her eğitim videosundan dinamik olarak rastgele yalnızca `1 kare` seçilir (`1 epoch = 600 kare`).
   - **Temiz Doğrulama:** Doğrulama setinde veri artırma uygulanmaz (`aug="test"`).
   - **Test Çıkarımı (`TTA Öncesi vs. Sonrası` Aynı Dosyada):** `10 Kare (TTA Yok)` ile `3 Kare [0.25, 0.50, 0.75] + Deterministik 2 Yönlü Horizontal Flip TTA` sonuçları yan yana raporlanır (`pred/opdai_optimized_results/comparison_before_after_tta.txt`).
