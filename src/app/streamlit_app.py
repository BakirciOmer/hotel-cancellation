import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.inference.predictor import MultiModelCancellationPredictor

st.set_page_config(page_title='Otel Rezervasyon İptal Tahmini (12 Model)', layout='wide')
st.title('Otel Rezervasyon İptal Tahmini — Çoklu Model Arayüzü')
st.caption('Eğitilen 12 modelin tamamını seçebilir, tekli veya CSV rezervasyon tahmini yapabilir ve modelleri karşılaştırabilirsiniz.')

bundle_file = ROOT_DIR / 'artifacts' / 'hotel_cancellation_audited' / 'all_models_bundle.joblib'
if not bundle_file.exists():
    st.error('all_models_bundle.joblib bulunamadı. Lütfen önce notebook Bölüm 12 hücrelerini çalıştırın.')
    st.stop()

@st.cache_resource
def load_predictor(path_str):
    return MultiModelCancellationPredictor(path_str)

predictor = load_predictor(str(bundle_file))

with st.sidebar:
    st.header('Model ve Eşik Ayarları')
    selected_model = st.selectbox(
        'Aktif Tahmin Modeli',
        options=predictor.model_order,
        index=predictor.model_order.index(predictor.default_model_name),
    )
    default_thr = float(predictor.models[selected_model]['threshold'])
    use_custom_thr = st.checkbox('Özel karar eşiği kullan', value=False)
    threshold = st.slider('Karar Eşiği', 0.10, 0.90, round(default_thr, 2), 0.01) if use_custom_thr else default_thr

def _opt_or_default(col_name, fallback_list):
    opts = predictor.categorical_options.get(col_name, [])
    return opts if opts else fallback_list

tab1, tab2, tab3 = st.tabs(['Tekli Rezervasyon Tahmini', '12 Model Karşılaştırması', 'Toplu CSV Tahmini'])

with tab1:
    col1, col2, col3 = st.columns(3)
    with col1:
        hotel = st.selectbox('Otel Türü', _opt_or_default('hotel', ['City Hotel', 'Resort Hotel']))
        lead_time = st.number_input('Lead Time (Gün)', min_value=0, max_value=800, value=int(predictor.numeric_defaults.get('lead_time', 60)))
        adr = st.number_input('Günlük Ortalama Fiyat (ADR)', min_value=0.0, max_value=1000.0, value=float(predictor.numeric_defaults.get('adr', 95.0)), step=1.0)
        deposit_type = st.selectbox('Depozito Türü', _opt_or_default('deposit_type', ['No Deposit', 'Non Refund', 'Refundable']))
    with col2:
        arrival_month = st.selectbox(
            'Varış Ayı',
            ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'],
            index=6,
        )
        week_nights = st.number_input('Hafta İçi Gece', min_value=0, max_value=50, value=int(predictor.numeric_defaults.get('stays_in_week_nights', 2)))
        weekend_nights = st.number_input('Hafta Sonu Gece', min_value=0, max_value=30, value=int(predictor.numeric_defaults.get('stays_in_weekend_nights', 1)))
        adults = st.number_input('Yetişkin Sayısı', min_value=1, max_value=20, value=int(predictor.numeric_defaults.get('adults', 2)))
    with col3:
        market_segment = st.selectbox('Pazar Segmenti', _opt_or_default('market_segment', ['Online TA', 'Offline TA/TO', 'Groups', 'Direct', 'Corporate']))
        customer_type = st.selectbox('Müşteri Türü', _opt_or_default('customer_type', ['Transient', 'Transient-Party', 'Contract', 'Group']))
        prev_cancel = st.number_input('Önceki İptal Sayısı', min_value=0, max_value=50, value=int(predictor.numeric_defaults.get('previous_cancellations', 0)))
        special_req = st.number_input('Özel İstek Sayısı', min_value=0, max_value=10, value=int(predictor.numeric_defaults.get('total_of_special_requests', 0)))

    row_dict = dict(predictor.categorical_defaults)
    row_dict.update(predictor.numeric_defaults)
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
        res_single = predictor.predict_with_model(selected_model, input_df, threshold=threshold)
        prob_val = float(res_single['cancel_probability'].iloc[0])
        pred_val = int(res_single['predicted_canceled'].iloc[0])
        m1, m2, m3 = st.columns(3)
        m1.metric('Seçili Model', selected_model)
        m2.metric('İptal Olasılığı', f'%{prob_val * 100:.2f}')
        m3.metric('Karar (Eşik: %.2f)' % threshold, 'İPTAL RİSKİ' if pred_val == 1 else 'İPTAL YOK')

        st.subheader('Bu Rezervasyon İçin Tüm 12 Modelin Çıktısı')
        all_df = predictor.predict_across_all_models(input_df, custom_threshold=threshold if use_custom_thr else None)
        st.dataframe(all_df, use_container_width=True)

with tab2:
    st.subheader('12 Model Test ve 5-Fold CV Performans Özeti')
    comp_rows = []
    for m_name in predictor.model_order:
        info = predictor.models[m_name]
        tm = info.get('test_metrics', {})
        cm = info.get('cv_metrics', {})
        comp_rows.append({
            'Model': m_name,
            'Eşik': round(float(info.get('threshold', 0.5)), 2),
            'Test F1 (0.50)': round(float(tm.get('F1-Score', 0.0)), 4),
            'Test F1 (OOF Eşik)': round(float(tm.get('F1-Score (OOF Eşik)', 0.0)), 4),
            'Test ROC-AUC': round(float(tm.get('ROC-AUC', 0.0)), 4),
            'CV F1 Mean': round(float(cm.get('CV F1 Mean', 0.0)), 4),
            'CV ROC-AUC Mean': round(float(cm.get('CV ROC-AUC Mean', 0.0)), 4),
        })
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True)

with tab3:
    uploaded = st.file_uploader('Rezervasyon CSV Dosyası Yükle', type=['csv'])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        batch_pred = predictor.predict_with_model(selected_model, batch_df, threshold=threshold)
        merged = pd.concat([batch_df.reset_index(drop=True), batch_pred.reset_index(drop=True)], axis=1)
        st.dataframe(merged.head(50), use_container_width=True)
        st.download_button(
            'Tahmin Sonuçlarını CSV İndir',
            data=merged.to_csv(index=False).encode('utf-8'),
            file_name=f'predictions_{selected_model.lower().replace(" ", "_")}.csv',
            mime='text/csv',
        )
