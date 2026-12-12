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

## Öne Çıkan 6 Model (Arayüz, Rapor ve Karbon Analizi ile Birebir Uyumlu)

Eğitim notebook'u 6 algoritmanın Default ve Balanced/Distance varyantlarıyla toplam **12 bağımsız pipeline** eğitir. Arayüzde rapordaki 6 öne çıkan model sadeleştirilmiş adlarıyla sunulur:

| Arayüz Adı | Pipeline Varyantı | Ölçekleme |
| :--- | :--- | :--- |
| **LightGBM** | LightGBM (Balanced) | Yok (Ağaç tabanlı) |
| **Random Forest** | Random Forest (Balanced) | Yok (Ağaç tabanlı) |
| **XGBoost** | XGBoost (Default) | Yok (Ağaç tabanlı) |
| **Decision Tree** | Decision Tree (Default) | Yok (Ağaç tabanlı) |
| **Logistic Regression** | Logistic Regression (Balanced) | `StandardScaler` |
| **KNN** | KNN (Distance-Weighted) | `StandardScaler` |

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

## Bireysel Ekip Deneyleri (`experiments/`) ve Nihai Model Skorları

Ham `hotel_bookings.csv` (`119.390` → temizlik sonrası `69.783` eğitim / `17.446` test, sızıntısız `Pipeline`) üzerinde eğitilen **6 resmi modelin** nihai test sonuçları *(rapor, karbon analizi ve canlı arayüzdeki `registry.json` ile birebir aynıdır)*:

| Model | Test Accuracy (0.50) | Test Precision (0.50) | Test Recall (0.50) | Test F1 (0.50) | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Balanced)** | `%84.92` | `0.6788` | `0.8582` | **`0.7580`** | **`0.9287`** |
| **Random Forest (Balanced)** | `%84.87` | `0.6862` | `0.8299` | `0.7512` | `0.9222` |
| **XGBoost (Default)** | **`%86.01`** | `0.7619` | `0.7155` | `0.7380` | `0.9261` |
| **Logistic Regression (Balanced)** | `%79.03` | `0.5805` | `0.8584` | `0.6926` | `0.8816` |
| **Decision Tree (Default)** | `%83.89` | `0.7324` | `0.6533` | `0.6906` | `0.9028` |
| **KNN (Distance-Weighted)** | `%81.67` | `0.6796` | `0.6324` | `0.6552` | `0.8639` |

- **Decision Tree** (`experiments/decision_tree/`): `entropy`, `max_depth=18`, `min_samples_leaf=35`, `min_samples_split=100` (iyileştirilmiş: `max_depth=20`, `min_samples_split=80`, `min_samples_leaf=30`, `ccp_alpha=0.0001`).
- **KNN** (`experiments/knn/`): `StandardScaler / MinMaxScaler / RobustScaler` karşılaştırması, K / mesafe / ağırlık GridSearch'ü ve dengesizlik yöntemleri (`Undersampling`, `Oversampling`, `SMOTE`, `CV Eşik Ayarı`).
- **Logistic Regression** (`experiments/logistic_regression/`): `GridSearchCV` ile `C` ve `class_weight` analizi (`C=1.0, class_weight='balanced'` korundu).
