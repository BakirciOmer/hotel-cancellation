import json
from pathlib import Path

import joblib
import pandas as pd


# Arayüzde öne çıkarılan 7 en iyi model (6 temel algoritma + Soft-Voting Ensemble) ve sadeleştirilmiş adları
UI_MODEL_DISPLAY_NAMES = {
    'Ensemble (Soft-Voting)': 'Ensemble (Soft-Voting)',
    'LightGBM (Balanced)': 'LightGBM',
    'XGBoost (Default)': 'XGBoost',
    'Random Forest (Balanced)': 'Random Forest',
    'Decision Tree (Default)': 'Decision Tree',
    'Logistic Regression (Balanced)': 'Logistic Regression',
    'KNN (Distance-Weighted)': 'KNN',
}


class ModelPipelineRegistry:
    """artifacts/04_model_pipelines/registry.json üzerinden istenen model pipeline'larını
    isteğe bağlı (lazy) olarak belleğe yükleyen ve tahmin üreten yardımcı sınıf."""

    def __init__(self, registry_path='artifacts/04_model_pipelines/registry.json', root_dir=None):
        self.registry_path = Path(registry_path)
        if not self.registry_path.is_absolute() and root_dir is not None:
            self.registry_path = Path(root_dir) / self.registry_path
        self.root_dir = Path(root_dir) if root_dir is not None else self.registry_path.resolve().parents[2]

        with open(self.registry_path, 'r', encoding='utf-8') as f:
            self.registry = json.load(f)

        self.models_meta = self.registry['models']
        self.model_order = self.registry.get('model_order', list(self.models_meta.keys()))
        self.default_model_name = self.registry.get('recommended_default_model', self.model_order[0])
        self.schema = self.registry['schema']
        self.input_columns = self.schema['input_columns']
        self.numeric_defaults = self.schema['numeric_defaults']
        self.categorical_defaults = self.schema['categorical_defaults']
        self.categorical_options = self.schema['categorical_options']
        self._loaded_pipelines = {}

    def list_models(self):
        return list(self.model_order)

    def list_ui_models(self):
        """Arayüz için seçilen 6 temel modeli (katalogda mevcut olanları) sırasıyla döndürür."""
        selected = [m for m in UI_MODEL_DISPLAY_NAMES if m in self.models_meta]
        return selected if selected else self.list_models()

    @staticmethod
    def get_display_name(model_name, clean=True):
        if clean and model_name in UI_MODEL_DISPLAY_NAMES:
            return UI_MODEL_DISPLAY_NAMES[model_name]
        return model_name

    def get_pipeline(self, model_name):
        if model_name not in self.models_meta:
            raise KeyError(f'Kayıtlı model bulunamadı: {model_name}')
        if model_name not in self._loaded_pipelines:
            rel_path = self.models_meta[model_name]['pipeline_path']
            full_path = self.root_dir / rel_path
            self._loaded_pipelines[model_name] = joblib.load(full_path)
        return self._loaded_pipelines[model_name]

    def prepare_dataframe(self, records_df):
        df_in = records_df.copy()
        for col in self.input_columns:
            if col not in df_in.columns:
                if col in self.numeric_defaults:
                    df_in[col] = self.numeric_defaults[col]
                else:
                    df_in[col] = self.categorical_defaults.get(col, 'Unknown')
        for col, default_val in self.numeric_defaults.items():
            if col in df_in.columns:
                df_in[col] = pd.to_numeric(df_in[col], errors='coerce').fillna(default_val)
        for col, default_val in self.categorical_defaults.items():
            if col in df_in.columns:
                df_in[col] = df_in[col].fillna(default_val).astype(str)
        return df_in[self.input_columns]

    def predict(self, model_name, records_df, threshold=None):
        meta = self.models_meta[model_name]
        pipe = self.get_pipeline(model_name)
        active_thr = float(meta['optimal_threshold'] if threshold is None else threshold)
        prepared = self.prepare_dataframe(records_df)
        probs = pipe.predict_proba(prepared)[:, 1]
        preds = (probs >= active_thr).astype(int)
        return pd.DataFrame({
            'model_name': model_name,
            'cancel_probability': probs,
            'threshold': active_thr,
            'predicted_canceled': preds,
        }, index=prepared.index)

    def predict_subset(self, model_names, records_df, custom_threshold=None, clean_names=False):
        """Tek bir rezervasyon satırı için seçili modellerin tahminlerini karşılaştırır."""
        if records_df.empty:
            raise ValueError('records_df en az bir satır içermelidir.')
        single_row = records_df.iloc[[0]]
        rows = []
        for m_name in model_names:
            out = self.predict(m_name, single_row, threshold=custom_threshold)
            prob = float(out['cancel_probability'].iloc[0])
            thr = float(out['threshold'].iloc[0])
            pred = int(out['predicted_canceled'].iloc[0])
            metrics = self.models_meta[m_name]['metrics']
            rows.append({
                'Model': self.get_display_name(m_name, clean=clean_names),
                'İptal Olasılığı (%)': round(prob * 100, 2),
                'Eşik': round(thr, 2),
                'Karar': 'İptal Riski (1)' if pred == 1 else 'İptal Yok (0)',
                'Test F1 (0.50)': metrics['test_f1_050'],
                'Test F1 (OOF)': metrics['test_f1_oof_thr'],
                'CV F1 Mean': metrics['cv_f1_mean'],
                'Test ROC-AUC': metrics['test_roc_auc'],
            })
        return pd.DataFrame(rows)

    def get_comparison_dataframe(self, model_names=None, clean_names=False):
        """Katalogdaki modellerin test ve 5-Fold CV metrik özetini DataFrame olarak döndürür."""
        target_models = model_names if model_names is not None else self.model_order
        rows = []
        for m_name in target_models:
            info = self.models_meta[m_name]
            metrics = info.get('metrics', {})
            rows.append({
                'Model': self.get_display_name(m_name, clean=clean_names),
                'Optimal Eşik': round(float(info.get('optimal_threshold', 0.5)), 2),
                'Test Accuracy': round(float(metrics.get('test_accuracy', 0.0)), 4),
                'Test Precision': round(float(metrics.get('test_precision', 0.0)), 4),
                'Test Recall': round(float(metrics.get('test_recall', 0.0)), 4),
                'Test F1 (0.50)': round(float(metrics.get('test_f1_050', 0.0)), 4),
                'Test F1 (OOF Eşik)': round(float(metrics.get('test_f1_oof_thr', 0.0)), 4),
                'Test ROC-AUC': round(float(metrics.get('test_roc_auc', 0.0)), 4),
                'CV F1 Mean': round(float(metrics.get('cv_f1_mean', 0.0)), 4),
                'CV ROC-AUC Mean': round(float(metrics.get('cv_roc_auc_mean', 0.0)), 4),
            })
        return pd.DataFrame(rows)
