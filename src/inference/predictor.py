import json
from pathlib import Path
import joblib
import pandas as pd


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

    def predict_subset(self, model_names, records_df, custom_threshold=None):
        rows = []
        for m_name in model_names:
            out = self.predict(m_name, records_df, threshold=custom_threshold)
            prob = float(out['cancel_probability'].iloc[0])
            thr = float(out['threshold'].iloc[0])
            pred = int(out['predicted_canceled'].iloc[0])
            metrics = self.models_meta[m_name]['metrics']
            rows.append({
                'Model': m_name,
                'İptal Olasılığı (%)': round(prob * 100, 2),
                'Eşik': round(thr, 2),
                'Karar': 'İptal Riski (1)' if pred == 1 else 'İptal Yok (0)',
                'Test F1 (0.50)': metrics['test_f1_050'],
                'Test F1 (OOF)': metrics['test_f1_oof_thr'],
                'CV F1 Mean': metrics['cv_f1_mean'],
                'Test ROC-AUC': metrics['test_roc_auc'],
            })
        return pd.DataFrame(rows)
