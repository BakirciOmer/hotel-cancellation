import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.inference.predictor import ModelPipelineRegistry

st.set_page_config(page_title='Otel Rezervasyon İptal Tahmini', layout='wide')
st.title('Otel Rezervasyon İptal Tahmini — Çoklu Model Arayüzü')
st.caption(
    'Öne çıkan 6 model (veya tüm 12 model) üzerinden tekli ve toplu CSV rezervasyon iptal tahmini yapabilir, '
    'modellerin performansını karşılaştırabilirsiniz.'
)

registry_file = ROOT_DIR / 'artifacts' / '04_model_pipelines' / 'registry.json'
if not registry_file.exists():
    st.error(
        'Model kataloğu (`artifacts/04_model_pipelines/registry.json`) bulunamadı. '
        'Lütfen önce `notebooks/hotel_cancellation_individual_pipelines.ipynb` dosyasını çalıştırın.'
    )
    st.stop()


@st.cache_resource
def load_registry(path_str, root_str):
    return ModelPipelineRegistry(registry_path=path_str, root_dir=root_str)


registry = load_registry(str(registry_file), str(ROOT_DIR))

with st.sidebar:
    st.header('Model ve Eşik Ayarları')
    show_all_models = st.checkbox('Tüm 12 model varyantını göster', value=False)
    active_models = registry.list_models() if show_all_models else registry.list_ui_models()
    clean_names = not show_all_models

    default_idx = (
        active_models.index(registry.default_model_name)
        if registry.default_model_name in active_models
        else 0
    )
    selected_model = st.selectbox(
        'Aktif Tahmin Modeli',
        options=active_models,
        index=default_idx,
        format_func=lambda m: registry.get_display_name(m, clean=clean_names),
    )

    default_thr = float(registry.models_meta[selected_model]['optimal_threshold'])
    use_custom_thr = st.checkbox('Özel karar eşiği kullan', value=False)
    threshold = (
        st.slider('Karar Eşiği', 0.10, 0.90, round(default_thr, 2), 0.01)
        if use_custom_thr
        else default_thr
    )
    st.caption(f'Seçili model için OOF optimal eşik: **{default_thr:.2f}**')


def _opt_or_default(col_name, fallback_list):
    opts = registry.categorical_options.get(col_name, [])
    return opts if opts else fallback_list


tab1, tab2, tab3 = st.tabs([
    'Tekli Rezervasyon Tahmini',
    'Model Karşılaştırması',
    'Toplu CSV Tahmini',
])

with tab1:
    col1, col2, col3 = st.columns(3)
    with col1:
        hotel = st.selectbox('Otel Türü', _opt_or_default('hotel', ['City Hotel', 'Resort Hotel']))
        lead_time = st.number_input(
            'Lead Time (Gün)',
            min_value=0,
            max_value=800,
            value=int(registry.numeric_defaults.get('lead_time', 60)),
        )
        adr = st.number_input(
            'Günlük Ortalama Fiyat (ADR)',
            min_value=0.0,
            max_value=1000.0,
            value=float(registry.numeric_defaults.get('adr', 95.0)),
            step=1.0,
        )
        deposit_type = st.selectbox(
            'Depozito Türü',
            _opt_or_default('deposit_type', ['No Deposit', 'Non Refund', 'Refundable']),
        )
    with col2:
        arrival_month = st.selectbox(
            'Varış Ayı',
            [
                'January', 'February', 'March', 'April', 'May', 'June',
                'July', 'August', 'September', 'October', 'November', 'December',
            ],
            index=6,
        )
        week_nights = st.number_input(
            'Hafta İçi Gece',
            min_value=0,
            max_value=50,
            value=int(registry.numeric_defaults.get('stays_in_week_nights', 2)),
        )
        weekend_nights = st.number_input(
            'Hafta Sonu Gece',
            min_value=0,
            max_value=30,
            value=int(registry.numeric_defaults.get('stays_in_weekend_nights', 1)),
        )
        adults = st.number_input(
            'Yetişkin Sayısı',
            min_value=1,
            max_value=20,
            value=int(registry.numeric_defaults.get('adults', 2)),
        )
    with col3:
        market_segment = st.selectbox(
            'Pazar Segmenti',
            _opt_or_default('market_segment', ['Online TA', 'Offline TA/TO', 'Groups', 'Direct', 'Corporate']),
        )
        customer_type = st.selectbox(
            'Müşteri Türü',
            _opt_or_default('customer_type', ['Transient', 'Transient-Party', 'Contract', 'Group']),
        )
        prev_cancel = st.number_input(
            'Önceki İptal Sayısı',
            min_value=0,
            max_value=50,
            value=int(registry.numeric_defaults.get('previous_cancellations', 0)),
        )
        special_req = st.number_input(
            'Özel İstek Sayısı',
            min_value=0,
            max_value=10,
            value=int(registry.numeric_defaults.get('total_of_special_requests', 0)),
        )

    row_dict = dict(registry.categorical_defaults)
    row_dict.update(registry.numeric_defaults)
    row_dict.update({
        'hotel': hotel,
        'lead_time': lead_time,
        'adr': adr,
        'deposit_type': deposit_type,
        'arrival_date_month': arrival_month,
        'stays_in_week_nights': week_nights,
        'stays_in_weekend_nights': weekend_nights,
        'adults': adults,
        'market_segment': market_segment,
        'customer_type': customer_type,
        'previous_cancellations': prev_cancel,
        'total_of_special_requests': special_req,
    })
    input_df = pd.DataFrame([row_dict])

    if st.button('Tahmin Et', type='primary'):
        res_single = registry.predict(selected_model, input_df, threshold=threshold)
        prob_val = float(res_single['cancel_probability'].iloc[0])
        pred_val = int(res_single['predicted_canceled'].iloc[0])

        m1, m2, m3 = st.columns(3)
        m1.metric('Seçili Model', registry.get_display_name(selected_model, clean=clean_names))
        m2.metric('İptal Olasılığı', f'%{prob_val * 100:.2f}')
        m3.metric(f'Karar (Eşik: {threshold:.2f})', 'İPTAL RİSKİ' if pred_val == 1 else 'İPTAL YOK')

        st.subheader(f'Bu Rezervasyon İçin {len(active_models)} Modelin Çıktısı')
        subset_df = registry.predict_subset(
            active_models,
            input_df,
            custom_threshold=threshold if use_custom_thr else None,
            clean_names=clean_names,
        )
        st.dataframe(subset_df, use_container_width=True)

with tab2:
    st.subheader(f'{len(active_models)} Model Test ve 5-Fold CV Performans Özeti')
    comp_df = registry.get_comparison_dataframe(model_names=active_models, clean_names=clean_names)
    st.dataframe(comp_df, use_container_width=True)

with tab3:
    uploaded = st.file_uploader('Rezervasyon CSV Dosyası Yükle', type=['csv'])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        batch_pred = registry.predict(selected_model, batch_df, threshold=threshold)
        merged = pd.concat([batch_df.reset_index(drop=True), batch_pred.reset_index(drop=True)], axis=1)
        st.dataframe(merged.head(50), use_container_width=True)
        slug = registry.models_meta[selected_model]['slug']
        st.download_button(
            'Tahmin Sonuçlarını CSV İndir',
            data=merged.to_csv(index=False).encode('utf-8'),
            file_name=f'predictions_{slug}.csv',
            mime='text/csv',
        )
