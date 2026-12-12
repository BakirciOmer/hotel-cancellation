import shutil
import sys
import zipfile
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.inference.predictor import ModelPipelineRegistry

DEFAULT_ARTIFACTS_GDRIVE_ID = '1DPf1HdZCaOGV5vYRrd7ZhrcJYarfDQi6'
ARTIFACTS_VERSION = 'v2_report_6models'

st.set_page_config(
    page_title='Otel Rezervasyon İptal Tahmini | ML Karar Destek Sistemi',
    page_icon='🏨',
    layout='wide',
    initial_sidebar_state='expanded',
)

# --- Özel Kurumsal Tema CSS ---
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1320px; }
    .hero-banner {
        background: linear-gradient(125deg, #0F172A 0%, #1E3A5F 58%, #0369A1 100%);
        color: #FFFFFF;
        padding: 1.45rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }
    .hero-banner h1 {
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 0.3rem 0;
        letter-spacing: -0.02em;
        color: #FFFFFF;
    }
    .hero-banner p {
        font-size: 0.94rem;
        margin: 0;
        color: #CBD5E1;
    }
    .badge-row { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 0.75rem; }
    .hero-badge {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #F8FAFC;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .kpi-label { font-size: 0.78rem; color: #64748B; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }
    .kpi-value { font-size: 1.45rem; font-weight: 700; color: #0F172A; margin-top: 0.15rem; white-space: nowrap; }
    .kpi-sub { font-size: 0.78rem; color: #475569; margin-top: 0.15rem; }
    .risk-card {
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        border: 1px solid #E2E8F0;
        background: #FFFFFF;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    }
    .risk-high { border-left: 6px solid #DC2626; background: linear-gradient(90deg, #FEF2F2 0%, #FFFFFF 35%); }
    .risk-mid  { border-left: 6px solid #D97706; background: linear-gradient(90deg, #FFFBEB 0%, #FFFFFF 35%); }
    .risk-low  { border-left: 6px solid #059669; background: linear-gradient(90deg, #ECFDF5 0%, #FFFFFF 35%); }
    .risk-pill {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        white-space: nowrap;
    }
    .pill-high { background: #FEE2E2; color: #991B1B; }
    .pill-mid  { background: #FEF3C7; color: #92400E; }
    .pill-low  { background: #D1FAE5; color: #065F46; }
    .factor-chip {
        display: inline-block;
        padding: 0.28rem 0.65rem;
        border-radius: 8px;
        font-size: 0.80rem;
        margin: 0.2rem 0.25rem 0.2rem 0;
        font-weight: 500;
    }
    .chip-risk { background: #FEE2E2; color: #991B1B; border: 1px solid #FECACA; }
    .chip-safe { background: #DCFCE7; color: #166534; border: 1px solid #BBF7D0; }
    .chip-info { background: #E0F2FE; color: #075985; border: 1px solid #BAE6FD; }
    .stTabs [data-baseweb="tab-list"] { gap: 0.45rem; }
    .stTabs [data-baseweb="tab"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.55rem 1.05rem;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0284C7 !important;
        color: #FFFFFF !important;
        border-color: #0284C7 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Model Kataloğu Yükleme (Bulut ortamında ilk açılışta / sürüm değişiminde Drive'dan otomatik indirme) ---
registry_file = ROOT_DIR / 'artifacts' / '04_model_pipelines' / 'registry.json'
version_file = ROOT_DIR / 'artifacts' / '.artifacts_version'


def _download_artifacts_from_drive(root_dir: Path, file_id: str) -> None:
    import gdown

    zip_path = root_dir / '_artifacts_download.zip'
    try:
        url = f'https://drive.google.com/uc?id={file_id}'
        out = gdown.download(url=url, output=str(zip_path), quiet=False)
        if not out or not zip_path.exists():
            raise RuntimeError('Google Drive indirmesi tamamlanamadı.')
        artifacts_dir = root_dir / 'artifacts'
        if artifacts_dir.exists():
            shutil.rmtree(artifacts_dir)
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(root_dir)
        version_file.write_text(ARTIFACTS_VERSION, encoding='utf-8')
    finally:
        if zip_path.exists():
            zip_path.unlink()


needs_download = not registry_file.exists()
if not needs_download and (
    not version_file.exists() or version_file.read_text(encoding='utf-8').strip() != ARTIFACTS_VERSION
):
    # Eski 7-modelli önbellek varsa temizleyip yeni 6-modelli zip'i indir
    if 'Ensemble (Soft-Voting)' in registry_file.read_text(encoding='utf-8'):
        needs_download = True
    else:
        version_file.write_text(ARTIFACTS_VERSION, encoding='utf-8')

if needs_download:
    try:
        gdrive_id = st.secrets.get('ARTIFACTS_GDRIVE_ID', DEFAULT_ARTIFACTS_GDRIVE_ID)
    except Exception:
        gdrive_id = DEFAULT_ARTIFACTS_GDRIVE_ID

    if gdrive_id:
        with st.spinner('📦 Eğitilmiş modeller Google Drive üzerinden indiriliyor (~32 MB)...'):
            try:
                _download_artifacts_from_drive(ROOT_DIR, gdrive_id)
            except Exception as exc:
                st.error(
                    f'Modeller otomatik indirilemedi: {exc}\n\n'
                    'Lütfen Drive paylaşım iznini kontrol edin veya `artifacts/` klasörünü proje köküne yerleştirin.'
                )
                st.stop()

if not registry_file.exists():
    st.error(
        'Model kataloğu (`artifacts/04_model_pipelines/registry.json`) bulunamadı. '
        'Lütfen önce eğitim notebook\'unu çalıştırın veya hazır `artifacts/` klasörünü ekleyin.'
    )
    st.stop()


@st.cache_resource
def load_registry(path_str, root_str):
    return ModelPipelineRegistry(registry_path=path_str, root_dir=root_str)


registry = load_registry(str(registry_file), str(ROOT_DIR))

# --- Üst Banner ---
best_m = registry.default_model_name
best_metrics = registry.models_meta[best_m]['metrics']
st.markdown(
    f"""
    <div class="hero-banner">
        <h1>🏨 Otel Rezervasyon İptal Tahmini — Karar Destek Paneli</h1>
        <p>Sızıntısız 5-Katlı Çapraz Doğrulama ile eğitilmiş çoklu makine öğrenmesi modelleri üzerinden canlı iptal riski analizi, toplu portföy taraması ve model karşılaştırması.</p>
        <div class="badge-row">
            <span class="hero-badge">⭐ Lider Model: {registry.get_display_name(best_m, clean=True)}</span>
            <span class="hero-badge">🎯 Test Accuracy: %{best_metrics['test_accuracy']*100:.2f}</span>
            <span class="hero-badge">📈 Test F1 (0.50): {best_metrics['test_f1_050']:.4f}</span>
            <span class="hero-badge">🔍 ROC-AUC: {best_metrics['test_roc_auc']:.4f}</span>
            <span class="hero-badge">🛡️ Leakage-Free Pipeline</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Yan Menü (Sidebar) ---
with st.sidebar:
    st.markdown('### ⚙️ Model ve Eşik Ayarları')
    all_models = registry.list_models()
    ui_models = registry.list_ui_models()
    show_all = False
    if len(all_models) > len(ui_models):
        show_all = st.checkbox(f'Tüm {len(all_models)} varyantı göster', value=False)

    active_models = all_models if show_all else ui_models
    clean_names = not show_all

    default_idx = active_models.index(best_m) if best_m in active_models else 0
    selected_model = st.selectbox(
        'Aktif Tahmin Modeli',
        options=active_models,
        index=default_idx,
        format_func=lambda m: registry.get_display_name(m, clean=clean_names),
    )

    sel_meta = registry.models_meta[selected_model]
    sel_metrics = sel_meta['metrics']
    opt_thr = float(sel_meta['optimal_threshold'])

    thr_mode = st.radio(
        'Karar Eşiği Modu',
        options=['Standart (0.50)', f'OOF Optimal ({opt_thr:.2f})', 'Özel Eşik'],
        index=1,
    )
    if thr_mode == 'Standart (0.50)':
        threshold = 0.50
    elif thr_mode.startswith('OOF'):
        threshold = opt_thr
    else:
        threshold = st.slider('Özel Karar Eşiği', 0.10, 0.90, round(opt_thr, 2), 0.01)

    st.divider()
    st.markdown('#### 📊 Seçili Model Özeti')
    c_a, c_b = st.columns(2)
    c_a.metric('Accuracy', f"%{sel_metrics['test_accuracy']*100:.2f}")
    c_b.metric('ROC-AUC', f"{sel_metrics['test_roc_auc']:.4f}")
    c_c, c_d = st.columns(2)
    c_c.metric('F1 (0.50)', f"{sel_metrics['test_f1_050']:.4f}")
    c_d.metric('F1 (OOF)', f"{sel_metrics['test_f1_oof_thr']:.4f}")
    st.caption(f"5-Fold CV F1: **{sel_metrics['cv_f1_mean']:.4f} ± {sel_metrics['cv_f1_std']:.4f}**")


def _opt(col_name, fallback):
    opts = registry.categorical_options.get(col_name, [])
    return opts if opts else fallback


def _safe_idx(options, value, default=0):
    return options.index(value) if value in options else default


# --- Hızlı Demo Senaryoları (Session State) ---
PRESETS = {
    'low': {
        'hotel': 'Resort Hotel', 'lead_time': 12, 'adr': 115.0, 'deposit_type': 'No Deposit',
        'arrival_date_month': 'July', 'stays_in_week_nights': 3, 'stays_in_weekend_nights': 2,
        'adults': 2, 'children': 1, 'market_segment': 'Direct', 'customer_type': 'Transient',
        'country': 'DEU', 'previous_cancellations': 0, 'total_of_special_requests': 2,
        'required_car_parking_spaces': 1, 'booking_changes': 1, 'room_changed': False,
    },
    'mid': {
        'hotel': 'City Hotel', 'lead_time': 55, 'adr': 105.0, 'deposit_type': 'No Deposit',
        'arrival_date_month': 'May', 'stays_in_week_nights': 2, 'stays_in_weekend_nights': 1,
        'adults': 2, 'children': 0, 'market_segment': 'Online TA', 'customer_type': 'Transient',
        'country': 'FRA', 'previous_cancellations': 0, 'total_of_special_requests': 1,
        'required_car_parking_spaces': 0, 'booking_changes': 0, 'room_changed': False,
    },
    'high': {
        'hotel': 'City Hotel', 'lead_time': 240, 'adr': 135.0, 'deposit_type': 'No Deposit',
        'arrival_date_month': 'August', 'stays_in_week_nights': 4, 'stays_in_weekend_nights': 2,
        'adults': 2, 'children': 0, 'market_segment': 'Online TA', 'customer_type': 'Transient',
        'country': 'PRT', 'previous_cancellations': 1, 'total_of_special_requests': 0,
        'required_car_parking_spaces': 0, 'booking_changes': 0, 'room_changed': False,
    },
}

if 'preset_state' not in st.session_state:
    st.session_state['preset_state'] = PRESETS['mid'].copy()


def _apply_preset(key):
    st.session_state['preset_state'] = PRESETS[key].copy()


def _risk_factors(row_dict):
    chips = []
    if row_dict['lead_time'] >= 120:
        chips.append(('risk', f"⏳ Uzun Lead Time ({row_dict['lead_time']} gün)"))
    elif row_dict['lead_time'] <= 21:
        chips.append(('safe', f"⚡ Kısa Lead Time ({row_dict['lead_time']} gün)"))

    if row_dict['previous_cancellations'] > 0:
        chips.append(('risk', f"⚠️ Geçmiş İptal Var ({row_dict['previous_cancellations']} kez)"))
    else:
        chips.append(('safe', '✅ Geçmiş İptal Yok'))

    if row_dict['total_of_special_requests'] >= 2:
        chips.append(('safe', f"⭐ Yüksek Bağlılık ({row_dict['total_of_special_requests']} özel istek)"))
    elif row_dict['total_of_special_requests'] == 0:
        chips.append(('risk', '📌 Özel İstek Yok (0)'))

    if row_dict['required_car_parking_spaces'] > 0:
        chips.append(('safe', '🅿️ Otopark Talebi (Çok Düşük İptal Sinyali)'))

    if row_dict['deposit_type'] == 'Non Refund':
        chips.append(('risk', '💳 Non Refund Segmenti (Tarihsel İptal Yüksek)'))

    if row_dict['reserved_room_type'] != row_dict['assigned_room_type']:
        chips.append(('safe', '🔄 Oda Yükseltme / Değişimi Yapıldı'))

    if row_dict['market_segment'] == 'Online TA':
        chips.append(('info', '🌐 Online TA Kanalı'))
    elif row_dict['market_segment'] == 'Direct':
        chips.append(('safe', '🏨 Direkt Otel Rezervasyonu'))
    return chips


# --- Sekmeler ---
tab1, tab2, tab3, tab4 = st.tabs([
    '🎯 Canlı Tahmin',
    '📊 Performans',
    '📂 Toplu CSV',
    '📘 Metodoloji',
])

# ==============================================================================
# TAB 1: CANLI RİSK ANALİZİ
# ==============================================================================
with tab1:
    st.markdown('#### Hızlı Sunum Senaryoları')
    p1, p2, p3 = st.columns(3)
    if p1.button('🟢 Düşük Risk (Aile)', use_container_width=True):
        _apply_preset('low')
    if p2.button('🟡 Orta Risk (Şehir)', use_container_width=True):
        _apply_preset('mid')
    if p3.button('🔴 Yüksek Risk (Online TA)', use_container_width=True):
        _apply_preset('high')

    ps = st.session_state['preset_state']
    st.markdown('#### Rezervasyon Bilgileri')

    c1, c2, c3 = st.columns(3)
    with c1:
        hotel_opts = _opt('hotel', ['City Hotel', 'Resort Hotel'])
        hotel = st.selectbox('Otel Türü', hotel_opts, index=_safe_idx(hotel_opts, ps['hotel']))

        months = [
            'January', 'February', 'March', 'April', 'May', 'June',
            'July', 'August', 'September', 'October', 'November', 'December',
        ]
        arrival_month = st.selectbox('Varış Ayı', months, index=_safe_idx(months, ps['arrival_date_month'], 6))

        lead_time = st.number_input('Lead Time (Gün)', 0, 750, int(ps['lead_time']))
        adr = st.number_input('Günlük Fiyat — ADR (€)', 0.0, 1000.0, float(ps['adr']), step=5.0)

        top_countries = ['PRT', 'GBR', 'FRA', 'ESP', 'DEU', 'ITA', 'IRL', 'BEL', 'BRA', 'USA', 'NLD', 'CHE', 'AUT', 'CN', 'Other']
        extra_countries = [c for c in _opt('country', []) if c not in top_countries]
        country_opts = top_countries + extra_countries
        country = st.selectbox('Müşteri Ülkesi', country_opts, index=_safe_idx(country_opts, ps['country']))

    with c2:
        week_nights = st.number_input('Hafta İçi Gece', 0, 40, int(ps['stays_in_week_nights']))
        weekend_nights = st.number_input('Hafta Sonu Gece', 0, 20, int(ps['stays_in_weekend_nights']))
        adults = st.number_input('Yetişkin Sayısı', 1, 10, int(ps['adults']))
        children = st.number_input('Çocuk Sayısı', 0, 10, int(ps['children']))
        room_changed = st.checkbox('Oda Değişimi Yapıldı', value=bool(ps['room_changed']))

    with c3:
        seg_opts = _opt('market_segment', ['Online TA', 'Offline TA/TO', 'Groups', 'Direct', 'Corporate'])
        market_segment = st.selectbox('Pazar Segmenti', seg_opts, index=_safe_idx(seg_opts, ps['market_segment']))

        dep_opts = _opt('deposit_type', ['No Deposit', 'Non Refund', 'Refundable'])
        deposit_type = st.selectbox('Depozito Türü', dep_opts, index=_safe_idx(dep_opts, ps['deposit_type']))

        cust_opts = _opt('customer_type', ['Transient', 'Transient-Party', 'Contract', 'Group'])
        customer_type = st.selectbox('Müşteri Türü', cust_opts, index=_safe_idx(cust_opts, ps['customer_type']))

        prev_cancel = st.number_input('Önceki İptal Sayısı', 0, 30, int(ps['previous_cancellations']))
        special_req = st.number_input('Özel İstek Sayısı', 0, 5, int(ps['total_of_special_requests']))
        sc1, sc2 = st.columns(2)
        parking = sc1.number_input('Otopark', 0, 5, int(ps['required_car_parking_spaces']))
        booking_changes = sc2.number_input('Değişiklik', 0, 15, int(ps['booking_changes']))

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
        'children': children,
        'market_segment': market_segment,
        'customer_type': customer_type,
        'country': country,
        'previous_cancellations': prev_cancel,
        'total_of_special_requests': special_req,
        'required_car_parking_spaces': parking,
        'booking_changes': booking_changes,
        'reserved_room_type': 'A',
        'assigned_room_type': 'D' if room_changed else 'A',
    })
    input_df = pd.DataFrame([row_dict])

    # Otomatik anlık tahmin + buton
    res_single = registry.predict(selected_model, input_df, threshold=threshold)
    prob_val = float(res_single['cancel_probability'].iloc[0])
    pred_val = int(res_single['predicted_canceled'].iloc[0])
    total_nights = week_nights + weekend_nights
    est_revenue = adr * max(total_nights, 1)

    if prob_val >= max(threshold, 0.60):
        risk_cls, pill_cls, risk_label = 'risk-high', 'pill-high', 'YÜKSEK İPTAL RİSKİ'
        advice = 'Ön ödeme / kart provizyonu doğrulaması veya varıştan 7 gün önce otomatik teyit araması önerilir.'
    elif prob_val >= min(threshold, 0.35):
        risk_cls, pill_cls, risk_label = 'risk-mid', 'pill-mid', 'ORTA İPTAL RİSKİ'
        advice = 'Rezervasyon yakından izlenmeli; esnek hatırlatma e-postası veya erken check-in teşviki sunulabilir.'
    else:
        risk_cls, pill_cls, risk_label = 'risk-low', 'pill-low', 'DÜŞÜK İPTAL RİSKİ'
        advice = 'Rezervasyonun gerçekleşme olasılığı yüksek. Standart karşılama süreci yeterlidir.'

    st.divider()
    left_res, right_res = st.columns([1.15, 1.35], gap='large')

    with left_res:
        sel_disp = registry.get_display_name(selected_model, clean=clean_names)
        decision_txt = 'İPTAL BEKLENİYOR (1)' if pred_val == 1 else 'GERÇEKLEŞECEK (0)'
        st.markdown(
            f"""
            <div class="risk-card {risk_cls}">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span class="kpi-label">Seçili Model: {sel_disp}</span>
                    <span class="risk-pill {pill_cls}">{risk_label}</span>
                </div>
                <div style="font-size:2.6rem; font-weight:800; color:#0F172A; margin:0.4rem 0 0.2rem 0;">
                    %{prob_val * 100:.1f}
                </div>
                <div style="font-size:0.92rem; color:#334155; margin-bottom:0.75rem;">
                    <b>Karar (Eşik {threshold:.2f}):</b> {decision_txt} &nbsp;|&nbsp;
                    <b>Tahmini Tutar:</b> €{est_revenue:,.0f} ({total_nights} gece)
                </div>
                <div style="font-size:0.86rem; color:#475569; background:#F8FAFC; padding:0.65rem 0.85rem; border-radius:8px; border:1px solid #E2E8F0;">
                    💡 <b>Operasyonel Öneri:</b> {advice}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('##### 🔍 Bu Rezervasyonun Öne Çıkan Risk Sinyalleri')
        chips_html = ''.join(
            f'<span class="factor-chip chip-{kind}">{txt}</span>'
            for kind, txt in _risk_factors(row_dict)
        )
        st.markdown(chips_html, unsafe_allow_html=True)

    with right_res:
        subset_df = registry.predict_subset(
            active_models,
            input_df,
            custom_threshold=threshold if thr_mode != f'OOF Optimal ({opt_thr:.2f})' else None,
            clean_names=clean_names,
        )
        cancel_votes = int((subset_df['Karar'] == 'İptal Riski (1)').sum())
        st.markdown(
            f'##### 🤝 Çoklu Model Konsensüsü ({cancel_votes}/{len(active_models)} model iptal riski öngörüyor)'
        )

        chart_df = subset_df[['Model', 'İptal Olasılığı (%)', 'Karar']].copy()
        bar = (
            alt.Chart(chart_df)
            .mark_bar(cornerRadiusEnd=6, height=20)
            .encode(
                x=alt.X('İptal Olasılığı (%):Q', scale=alt.Scale(domain=[0, 100]), title='İptal Olasılığı (%)'),
                y=alt.Y('Model:N', sort='-x', title='', axis=alt.Axis(labelLimit=160, labelOverlap=False)),
                color=alt.Color(
                    'Karar:N',
                    scale=alt.Scale(
                        domain=['İptal Riski (1)', 'İptal Yok (0)'],
                        range=['#EF4444', '#10B981'],
                    ),
                    legend=alt.Legend(orient='bottom', title='', columns=2),
                ),
                tooltip=['Model', 'İptal Olasılığı (%)', 'Karar'],
            )
            .properties(height=275)
        )
        rule = (
            alt.Chart(pd.DataFrame({'thr': [threshold * 100]}))
            .mark_rule(color='#0F172A', strokeDash=[4, 4], strokeWidth=2)
            .encode(x='thr:Q')
        )
        st.altair_chart(bar + rule, use_container_width=True)

    with st.expander('📋 Tüm Modellerin Detaylı Tahmin ve Metrik Tablosu', expanded=False):
        st.dataframe(subset_df, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: MODEL PERFORMANS PANOSU
# ==============================================================================
with tab2:
    comp_df = registry.get_comparison_dataframe(model_names=active_models, clean_names=clean_names)

    top_acc = comp_df.loc[comp_df['Test Accuracy'].idxmax()]
    top_f1 = comp_df.loc[comp_df['Test F1 (0.50)'].idxmax()]
    top_f1_oof = comp_df.loc[comp_df['Test F1 (OOF Eşik)'].idxmax()]
    top_auc = comp_df.loc[comp_df['Test ROC-AUC'].idxmax()]

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f'<div class="kpi-card"><div class="kpi-label">En Yüksek Accuracy</div>'
        f'<div class="kpi-value">%{top_acc["Test Accuracy"]*100:.2f}</div>'
        f'<div class="kpi-sub">{top_acc["Model"]}</div></div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        f'<div class="kpi-card"><div class="kpi-label">En Yüksek F1 (0.50)</div>'
        f'<div class="kpi-value">{top_f1["Test F1 (0.50)"]:.4f}</div>'
        f'<div class="kpi-sub">{top_f1["Model"]}</div></div>',
        unsafe_allow_html=True,
    )
    k3.markdown(
        f'<div class="kpi-card"><div class="kpi-label">En Yüksek F1 (OOF Eşik)</div>'
        f'<div class="kpi-value">{top_f1_oof["Test F1 (OOF Eşik)"]:.4f}</div>'
        f'<div class="kpi-sub">{top_f1_oof["Model"]}</div></div>',
        unsafe_allow_html=True,
    )
    k4.markdown(
        f'<div class="kpi-card"><div class="kpi-label">En Yüksek ROC-AUC</div>'
        f'<div class="kpi-value">{top_auc["Test ROC-AUC"]:.4f}</div>'
        f'<div class="kpi-sub">{top_auc["Model"]}</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown('')
    st.markdown('#### 📈 Modellerin Temel Metrik Karşılaştırması')
    melted = comp_df.melt(
        id_vars=['Model'],
        value_vars=['Test Accuracy', 'Test F1 (0.50)', 'Test F1 (OOF Eşik)', 'Test ROC-AUC'],
        var_name='Metrik',
        value_name='Skor',
    )
    perf_chart = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, clip=True)
        .encode(
            x=alt.X('Model:N', sort=comp_df['Model'].tolist(), axis=alt.Axis(labelAngle=-15, labelLimit=140, labelOverlap=False), title=''),
            y=alt.Y('Skor:Q', scale=alt.Scale(domain=[0.60, 0.96]), title='Skor'),
            xOffset='Metrik:N',
            color=alt.Color(
                'Metrik:N',
                scale=alt.Scale(
                    domain=['Test Accuracy', 'Test F1 (0.50)', 'Test F1 (OOF Eşik)', 'Test ROC-AUC'],
                    range=['#2563EB', '#F59E0B', '#10B981', '#9333EA'],
                ),
                legend=alt.Legend(orient='bottom', title='', columns=4),
            ),
            tooltip=['Model', 'Metrik', alt.Tooltip('Skor:Q', format='.4f')],
        )
        .properties(height=320)
    )
    st.altair_chart(perf_chart, use_container_width=True)

    cm_model_disp = registry.get_display_name(selected_model, clean=clean_names)
    st.markdown(f'#### 🧩 Karışıklık Matrisi ({cm_model_disp})')
    cm_data = sel_metrics.get('confusion_matrix')
    if cm_data:
        cm_df = pd.DataFrame([
            {'Gerçek': 'İptal Yok', 'Tahmin': 'İptal Yok', 'Adet': cm_data['tn']},
            {'Gerçek': 'İptal Yok', 'Tahmin': 'İptal Var', 'Adet': cm_data['fp']},
            {'Gerçek': 'İptal Var', 'Tahmin': 'İptal Yok', 'Adet': cm_data['fn']},
            {'Gerçek': 'İptal Var', 'Tahmin': 'İptal Var', 'Adet': cm_data['tp']},
        ])
        total_n = cm_df['Adet'].sum()
        cm_df['Etiket'] = cm_df['Adet'].apply(lambda x: f'{x:,} (%{x/total_n*100:.1f})')
        base_cm = alt.Chart(cm_df).encode(
            x=alt.X('Tahmin:N', title='Tahmin Edilen', axis=alt.Axis(labelAngle=0)),
            y=alt.Y('Gerçek:N', title='Gerçek Değer'),
        )
        heat = base_cm.mark_rect(cornerRadius=6).encode(
            color=alt.Color('Adet:Q', scale=alt.Scale(scheme='blues'), legend=None),
            tooltip=['Gerçek', 'Tahmin', 'Adet'],
        )
        text = base_cm.mark_text(fontSize=14, fontWeight='bold').encode(
            text='Etiket:N',
            color=alt.condition(alt.datum.Adet > total_n * 0.35, alt.value('#FFFFFF'), alt.value('#0F172A')),
        )
        st.altair_chart((heat + text).properties(height=260), use_container_width=True)
    else:
        st.info('Bu model için karışıklık matrisi meta verisi kaydedilmemiş.')

    st.markdown('#### 📋 Tüm Modellerin Test ve 5-Katlı CV Özet Tablosu')
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 3: TOPLU CSV PORTFÖY TARAMA
# ==============================================================================
with tab3:
    st.markdown('#### Toplu Rezervasyon Risk Analizi')
    u1, u2 = st.columns([2, 1])
    uploaded = u1.file_uploader('Rezervasyon CSV dosyası yükleyin', type=['csv'])
    sample_csv_path = ROOT_DIR / 'data' / 'processed' / 'sample_reservations_raw.csv'
    use_sample = u2.button(
        '⚡ Örnek 200 Rezervasyonu Yükle',
        use_container_width=True,
        disabled=not sample_csv_path.exists(),
    )

    if use_sample:
        st.session_state['batch_df'] = pd.read_csv(sample_csv_path)
    elif uploaded is not None:
        st.session_state['batch_df'] = pd.read_csv(uploaded)

    batch_df = st.session_state.get('batch_df')
    if batch_df is not None:
        batch_pred = registry.predict(selected_model, batch_df, threshold=threshold)
        merged = pd.concat([batch_df.reset_index(drop=True), batch_pred.reset_index(drop=True)], axis=1)
        merged['risk_seviyesi'] = pd.cut(
            merged['cancel_probability'],
            bins=[-0.01, 0.35, 0.65, 1.01],
            labels=['Düşük', 'Orta', 'Yüksek'],
        )

        total_rows = len(merged)
        risky_rows = int((merged['predicted_canceled'] == 1).sum())
        avg_prob = float(merged['cancel_probability'].mean())

        if {'adr', 'stays_in_week_nights', 'stays_in_weekend_nights'}.issubset(merged.columns):
            nights_s = (merged['stays_in_week_nights'].fillna(0) + merged['stays_in_weekend_nights'].fillna(0)).clip(lower=1)
            rev_at_risk = float((merged.loc[merged['predicted_canceled'] == 1, 'adr'].fillna(0) * nights_s[merged['predicted_canceled'] == 1]).sum())
        else:
            rev_at_risk = 0.0

        b1, b2, b3, b4 = st.columns(4)
        b1.metric('Toplam Rezervasyon', f'{total_rows:,}')
        b2.metric('İptal Riskli Kayıt', f'{risky_rows:,} (%{risky_rows/max(total_rows,1)*100:.1f})')
        b3.metric('Ortalama İptal Olasılığı', f'%{avg_prob*100:.1f}')
        b4.metric('Risk Altındaki Tahmini Gelir', f'€{rev_at_risk:,.0f}')

        hist = (
            alt.Chart(merged)
            .mark_bar(color='#0284C7', cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X('cancel_probability:Q', bin=alt.Bin(maxbins=25), title='İptal Olasılığı'),
                y=alt.Y('count():Q', title='Rezervasyon Sayısı'),
                tooltip=['count()'],
            )
            .properties(height=220, title='Portföy İptal Olasılığı Dağılımı')
        )
        st.altair_chart(hist, use_container_width=True)

        only_risky = st.checkbox('Yalnızca iptal riski yüksek (1) rezervasyonları göster', value=False)
        view_df = merged[merged['predicted_canceled'] == 1] if only_risky else merged
        st.dataframe(view_df.head(100), use_container_width=True)

        slug = sel_meta['slug']
        st.download_button(
            '⬇️ Tahmin Sonuçlarını CSV Olarak İndir',
            data=merged.to_csv(index=False).encode('utf-8'),
            file_name=f'predictions_{slug}.csv',
            mime='text/csv',
            type='primary',
        )
    else:
        st.info('Başlamak için bir CSV dosyası yükleyin veya sağdaki **Örnek 200 Rezervasyonu Yükle** butonuna tıklayın.')

# ==============================================================================
# TAB 4: PROJE & METODOLOJİ
# ==============================================================================
with tab4:
    m_left, m_right = st.columns(2, gap='large')
    with m_left:
        st.markdown(
            """
            #### 🛡️ Veri Sızıntısı Önleme Mimarisi
            - **Hedef Sızıntısı Temizliği:** `reservation_status` ve `reservation_status_date` sütunları eğitimden tamamen çıkarılmıştır.
            - **Tekrarlı Kayıt Temizliği:** `drop_duplicates()` ile ~32.000 tekrarlı kayıt train/test ayrımından önce temizlenerek ezberleme önlenmiştir.
            - **Sızıntısız Pipeline:** `children` medyanı, `adr` %99.9 üst sınırı, nadir `country`/`agent` eşiği (`%1`) ve ölçekleyiciler (`StandardScaler` / `RobustScaler`) her fold'da yalnızca eğitim verisinden öğrenilir.
            - **Karar Eşiği:** `%27.5` iptal oranına sahip dengesiz veri setinde hem standart `0.50` eşiği hem de 5-katlı OOF üzerinden F1-maksimum eşik desteklenir.
            """
        )
    with m_right:
        st.markdown(
            """
            #### 🤖 Kullanılan 6 Model (Rapor & Karbon Analizi ile Birebir Uyumlu)
            1. **LightGBM:** `n_estimators=600`, `lr=0.04`, `num_leaves=127`, `min_child_samples=40`, `class_weight='balanced'`.
            2. **Random Forest:** `n_estimators=150`, `max_depth=25`, `min_samples_split=10`, `class_weight='balanced'`.
            3. **XGBoost:** `n_estimators=600`, `lr=0.06`, `max_depth=8`.
            4. **Decision Tree:** `criterion='entropy'`, `max_depth=18`, `min_samples_split=100`, `min_samples_leaf=35`.
            5. **Logistic Regression:** `C=1.0`, `max_iter=1000`, `class_weight='balanced'`, `StandardScaler`.
            6. **KNN:** `K=11`, `weights='distance'`, `StandardScaler`.
            """
        )
