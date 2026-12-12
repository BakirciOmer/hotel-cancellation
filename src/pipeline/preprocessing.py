from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

from src.features import HotelFeatureTransformer

CAT_COLS = [
    'hotel', 'arrival_date_year', 'meal', 'country', 'market_segment',
    'distribution_channel', 'reserved_room_type', 'assigned_room_type',
    'deposit_type', 'agent', 'customer_type',
]

BINARY_COLS = [
    'is_repeated_guest', 'is_company', 'room_changed',
    'has_prev_cancel', 'has_agent',
]

CONTINUOUS_COLS = [
    'lead_time', 'lead_time_log', 'arrival_date_week_number',
    'arrival_date_day_of_month', 'arrival_month_sin', 'arrival_month_cos',
    'stays_in_weekend_nights', 'stays_in_week_nights', 'total_nights',
    'adults', 'children', 'babies', 'total_guests',
    'previous_cancellations', 'previous_bookings_not_canceled',
    'booking_changes', 'days_in_waiting_list', 'adr',
    'required_car_parking_spaces', 'total_of_special_requests',
]

SCALER_MAP = {
    'standard': StandardScaler,
    'robust': RobustScaler,
    'minmax': MinMaxScaler,
}


def build_preprocessing_pipeline(
    scale_numeric=False,
    scaler_type='standard',
    rare_threshold=0.01,
    adr_quantile=0.999,
):
    """Ön işleme ve özellik mühendisliği pipeline'ını oluşturur.

    Parametreler
    ------------
    scale_numeric : bool
        Sayısal sütunların ölçeklenip ölçeklenmeyeceği (ağaç modelleri için False,
        Logistic Regression ve KNN için True).
    scaler_type : {'standard', 'robust', 'minmax'}
        `scale_numeric=True` iken kullanılacak ölçekleyici.
    """
    if scale_numeric:
        if scaler_type not in SCALER_MAP:
            raise ValueError(f"Desteklenmeyen scaler_type: {scaler_type}. Seçenekler: {list(SCALER_MAP)}")
        num_transformer = SCALER_MAP[scaler_type]()
    else:
        num_transformer = 'passthrough'

    col_transformer = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT_COLS),
            ('bin', 'passthrough', BINARY_COLS),
            ('num', num_transformer, CONTINUOUS_COLS),
        ],
        remainder='drop',
    )
    return Pipeline([
        ('feat_eng', HotelFeatureTransformer(rare_threshold=rare_threshold, adr_quantile=adr_quantile)),
        ('encode_scale', col_transformer),
    ])
