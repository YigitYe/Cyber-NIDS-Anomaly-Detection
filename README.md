# 🛡️ NIDS — Makine Öğrenmesi ile Ağ Saldırı Tespiti

Ağ trafiğinden **anomali / saldırı tespiti** yapan bir Network Intrusion Detection System (NIDS). CICIDS2017 veri seti üzerinde eğitilen makine öğrenmesi modelleriyle normal ve saldırı trafiğini sınıflandırır.

## 🔬 İçerik

- **`nids_anomaly_detection.ipynb`** — veri ön işleme, özellik mühendisliği, model eğitimi ve değerlendirme
- **`train.py`** — model eğitim betiği (Random Forest & MLP)
- **`app.py`** — Streamlit tabanlı arayüz (canlı tahmin / metrik görüntüleme)
- **`metrics.json`** — model performans metrikleri

## 🧠 Modeller

- Random Forest
- MLP (Multi-Layer Perceptron / Yapay Sinir Ağı)

## 🛠️ Teknolojiler

Python · scikit-learn · pandas · NumPy · Streamlit

## 🚀 Çalıştırma

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## 📦 Veri Seti & Modeller

> ⚠️ Veri seti (CICIDS2017 CSV'leri) ve eğitilmiş model dosyaları (`*.pkl`) GitHub'ın 100 MB dosya limitini aştığı için repoya dahil **edilmemiştir**.
>
> - **Veri seti:** [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) adresinden indirilebilir.
> - **Modeller:** `train.py` çalıştırılarak yeniden üretilebilir.
