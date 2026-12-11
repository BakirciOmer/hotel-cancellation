from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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

def build_preprocessing_pipeline(scale_numeric=False, rare_threshold=0.01, adr_quantile=0.999):
    num_transformer = StandardScaler() if scale_numeric else 'passthrough'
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
