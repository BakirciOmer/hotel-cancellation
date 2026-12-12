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

## Öne Çıkan 6 Model (Arayüz Seçimi)

Eğitim notebook'u 6 algoritmanın Default ve Balanced/Distance varyantlarıyla toplam **12 bağımsız pipeline** eğitir. Arayüzde her algoritmanın en iyi performans gösteren varyantı sadeleştirilmiş adıyla varsayılan olarak sunulur (isteğe bağlı olarak tüm 12 varyant da açılabilir):

| Arayüz Adı | Pipeline Varyantı | Ölçekleme |
| :--- | :--- | :--- |
| **Random Forest** | Random Forest (Balanced) | Yok (Ağaç tabanlı) |
| **XGBoost** | XGBoost (Default) | Yok (Ağaç tabanlı) |
| **LightGBM** | LightGBM (Balanced) | Yok (Ağaç tabanlı) |
| **Decision Tree** | Decision Tree (Default) | Yok (Ağaç tabanlı) |
| **Logistic Regression** | Logistic Regression (Balanced, `C=10`) | `StandardScaler` |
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

## Bireysel Ekip Deneyleri (`experiments/`)

- **Decision Tree** (`experiments/decision_tree/`): `entropy`, `max_depth=18`, `min_samples_leaf=35`, `min_samples_split=100` (Test F1: `0.6816`, ROC-AUC: `0.8972`).
- **KNN** (`experiments/knn/`): `StandardScaler / MinMaxScaler / RobustScaler` karşılaştırması, K / mesafe / ağırlık GridSearch'ü ve dengesizlik yöntemleri (`Undersampling`, `Oversampling`, `SMOTE`, `CV Eşik Ayarı` — en iyi F1: `0.6853`, `t=0.42`, `K=11`, Manhattan, `RobustScaler`).
- **Logistic Regression** (`experiments/logistic_regression/`): `GridSearchCV` ile `C=10`, `class_weight='balanced'` optimizasyonu (Test F1: `0.6760`, Recall: `0.8293`, ROC-AUC: `0.8731`).
