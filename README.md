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

## Bireysel Ekip Deneyleri (`experiments/`) ve Nihai Model Skorları

Ham `hotel_bookings.csv` (`119.390` → temizlik sonrası `69.783` eğitim / `17.446` test, `arrival_month_sin/cos` dahil sızıntısız `Pipeline`) üzerinde eğitilen **7 resmi modelin** nihai test ve 5-katlı CV sonuçları *(canlı arayüzdeki `registry.json` ile birebir aynıdır)*:

| Model | Test Accuracy (0.50) | Test F1 (0.50) | Test F1 (OOF Eşik) | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Ensemble (Soft-Voting)** *(7. Model)* | **`%86.04`** | **`0.7606`** | **`0.7607`** *(t=0.48)* | **`0.9294`** |
| **XGBoost (Default)** | **`%86.19`** | `0.7405` | `0.7602` *(t=0.37)* | `0.9284` |
| **LightGBM (Balanced)** | `%84.78` | `0.7575` | `0.7597` *(t=0.56)* | `0.9287` |
| **Random Forest (Balanced)** | `%84.97` | `0.7558` | `0.7518` *(t=0.56)* | `0.9255` |
| **Decision Tree (Default)** | `%83.98` | `0.6919` | `0.7230` *(t=0.33)* | `0.9061` |
| **Logistic Regression (Balanced)** | `%79.03` | `0.6926` | `0.6965` *(t=0.56)* | `0.8816` |
| **KNN (Distance-Weighted)** | `%81.96` | `0.6653` | `0.6789` *(t=0.38)* | `0.8664` |

- **Decision Tree** (`experiments/decision_tree/`): `entropy`, `max_depth=18`, `min_samples_leaf=35`, `min_samples_split=100` (iyileştirilmiş: `max_depth=20`, `min_samples_split=80`, `min_samples_leaf=30`, `ccp_alpha=0.0001`).
- **KNN** (`experiments/knn/`): `StandardScaler / MinMaxScaler / RobustScaler` karşılaştırması, K / mesafe / ağırlık GridSearch'ü ve dengesizlik yöntemleri (`Undersampling`, `Oversampling`, `SMOTE`, `CV Eşik Ayarı`).
- **Logistic Regression** (`experiments/logistic_regression/`): `GridSearchCV` ile `C` ve `class_weight` analizi (`C=1.0, class_weight='balanced'` korundu).
