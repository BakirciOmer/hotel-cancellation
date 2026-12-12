# Otel Rezervasyon İptal Tahmini (`hotel-cancellation-ml`)

Bu proje, otel rezervasyon verileri (`hotel_bookings.csv`) üzerinden bir rezervasyonun iptal edilip edilmeyeceğini (`is_canceled`) tahmin etmek için geliştirilmiş **sızıntısız (leakage-free)** uçtan uca makine öğrenmesi pipeline'ını, model kayıt sistemini ve Streamlit arayüzünü içerir.

## Proje Yapısı

```text
hotel-cancellation-ml/
├── app.py                                       # Streamlit giriş noktası
├── requirements.txt                             # Python bağımlılıkları
├── notebooks/
│   └── hotel_cancellation_individual_pipelines.ipynb  # 12 model için uçtan uca eğitim & CV notebook'u
├── src/
│   ├── features.py                              # HotelFeatureTransformer (sızıntısız özellik mühendisliği)
│   ├── pipeline/
│   │   ├── feature_engineering.py               # HotelFeatureTransformer yeniden dışa aktarımı
│   │   └── preprocessing.py                     # ColumnTransformer + scaler pipeline kurucu
│   ├── inference/
│   │   └── predictor.py                         # ModelPipelineRegistry (lazy loading + OOF eşikler)
│   └── app/
│       └── streamlit_app.py                     # Çoklu model Streamlit arayüzü
└── experiments/                                 # Ekip üyelerinin bireysel model & hiperparametre deneyleri
    ├── decision_tree/
    ├── knn/
    └── logistic_regression/
```

## Öne Çıkan 7 Model (Arayüz Seçimi)

Eğitim notebook'u 6 algoritmanın Default ve Balanced/Distance varyantları + **Soft-Voting Ensemble** ile toplam **13 bağımsız pipeline** eğitir. Arayüzde öne çıkan 7 model sadeleştirilmiş adlarıyla varsayılan olarak sunulur (isteğe bağlı olarak tüm 13 varyant da açılabilir):

| Arayüz Adı | Pipeline Varyantı | Ölçekleme |
| :--- | :--- | :--- |
| **Ensemble (Soft-Voting)** | LGBM + XGBoost + RF + HistGB (`0.40/0.30/0.15/0.15`) | Yok (Ağaç tabanlı) |
| **Random Forest** | Random Forest (Balanced) | Yok (Ağaç tabanlı) |
| **XGBoost** | XGBoost (Default) | Yok (Ağaç tabanlı) |
| **LightGBM** | LightGBM (Balanced) | Yok (Ağaç tabanlı) |
| **Decision Tree** | Decision Tree (Default) | Yok (Ağaç tabanlı) |
| **Logistic Regression** | Logistic Regression (Balanced, `C=1.0`) | `StandardScaler` |
| **KNN** | KNN (Distance-Weighted, `K=11`, Manhattan) | `RobustScaler` |

## Kurulum ve Çalıştırma

### 1. Ortamı Hazırlama

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Veri Setini Yerleştirme

Kaggle'dan indirilen `hotel_bookings.csv` dosyasını şu konuma koyun:

```text
data/raw/hotel_bookings.csv
```

### 3. Modelleri Eğitme

`notebooks/hotel_cancellation_individual_pipelines.ipynb` notebook'unu baştan sona çalıştırın. Bu işlem:
- 12 bağımsız `.joblib` pipeline dosyasını `artifacts/04_model_pipelines/` altına kaydeder,
- 5-katlı Stratified CV ve OOF optimal karar eşiklerini hesaplar,
- `artifacts/04_model_pipelines/registry.json` katalog dosyasını oluşturur.

### 4. Arayüzü Başlatma

```bash
streamlit run app.py
```

## Bireysel Ekip Deneyleri (`experiments/`) ve Optimizasyon Özeti

Ortak `69.572` eğitim / `17.394` test (102 özellik) ayrımı üzerinde **birebir aynı `0.50` eşiğinde tekil eğitimle** (`main` vs `develop`) doğrulanmış karşılaştırma:

| Model | Eski Acc → Yeni Acc | Eski F1 → Yeni F1 | Eski AUC → Yeni AUC |
| :--- | :---: | :---: | :---: |
| **Ensemble (Soft-Voting)** *(Yeni 7. Model)* | — → **`0.8549`** | — → **`0.7472`** *(Opt: **0.7511**)* | — → **`0.9241`** |
| **LightGBM (Balanced)** | `0.8436` → **`0.8450`** | `0.7453` → **`0.7486`** | `0.9238` → `0.9236` |
| **Random Forest (Balanced)** | `0.8356` → **`0.8449`** | `0.7362` → **`0.7443`** | `0.9164` → **`0.9192`** |
| **XGBoost (Default)** | `0.8541` → **`0.8548`** | `0.7198` → **`0.7226`** | `0.9204` → **`0.9233`** |
| **Decision Tree (Default)** | `0.8374` → **`0.8404`** | `0.6816` → **`0.6869`** | `0.8972` → **`0.9008`** |
| **Logistic Regression (Balanced)** | `0.7829` → `0.7829` *(korundu)* | `0.6761` → `0.6761` | `0.8730` → `0.8730` |
| **KNN (Distance-Weighted)** | `0.8191` → **`0.8259`** | `0.6528` → **`0.6704`** | `0.8619` → **`0.8714`** |

*(OOF eşik optimizasyonu ve Weighted Blend / Stacking Ensemble ile Test Accuracy `%85.36`, Test ROC-AUC `0.9244`, OOF F1 `0.7488` seviyesine ulaşmaktadır.)*

- **Decision Tree** (`experiments/decision_tree/`): `entropy`, `max_depth=18`, `min_samples_leaf=35`, `min_samples_split=100` (iyileştirilmiş: `max_depth=20`, `min_samples_split=80`, `min_samples_leaf=30`, `ccp_alpha=0.0001`).
- **KNN** (`experiments/knn/`): `StandardScaler / MinMaxScaler / RobustScaler` karşılaştırması, K / mesafe / ağırlık GridSearch'ü ve dengesizlik yöntemleri (`Undersampling`, `Oversampling`, `SMOTE`, `CV Eşik Ayarı`).
- **Logistic Regression** (`experiments/logistic_regression/`): `GridSearchCV` ile `C` ve `class_weight` analizi (`C=1.0, class_weight='balanced'` korundu).
