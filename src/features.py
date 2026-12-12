import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class HotelFeatureTransformer(BaseEstimator, TransformerMixin):
    """Her fit() çağrısında istatistikleri yalnızca verilen eğitim verisinden öğrenen
    sızıntısız (leakage-free) ön işleme ve özellik mühendisliği dönüştürücüsü."""

    MONTH_MAP = {
        'January': 1, 'February': 2, 'March': 3, 'April': 4,
        'May': 5, 'June': 6, 'July': 7, 'August': 8,
        'September': 9, 'October': 10, 'November': 11, 'December': 12,
    }

    def __init__(self, rare_threshold=0.01, adr_quantile=0.999):
        self.rare_threshold = rare_threshold
        self.adr_quantile = adr_quantile

    @staticmethod
    def _format_agent(val):
        if pd.isna(val):
            return 'NoAgent'
        try:
            return str(int(float(val)))
        except (ValueError, TypeError):
            return str(val)

    def fit(self, X, y=None):
        df_fit = X.copy()
        self.children_median_ = float(
            pd.to_numeric(df_fit['children'], errors='coerce').median()
        )
        self.adr_upper_limit_ = float(
            pd.to_numeric(df_fit['adr'], errors='coerce').quantile(self.adr_quantile)
        )

        df_fit['country'] = df_fit['country'].fillna('Unknown').astype(str)
        df_fit['agent'] = df_fit['agent'].apply(self._format_agent)

        self.common_cats_ = {}
        for col in ['country', 'agent']:
            freq = df_fit[col].value_counts(normalize=True)
            self.common_cats_[col] = set(freq[freq >= self.rare_threshold].index)

        return self

    def transform(self, X):
        part = X.copy()

        if 'is_company' not in part.columns:
            if 'company' in part.columns:
                part['is_company'] = part['company'].notnull().astype(int)
            else:
                part['is_company'] = 0

        part['children'] = (
            pd.to_numeric(part['children'], errors='coerce')
            .fillna(self.children_median_)
            .clip(lower=0)
            .astype(int)
        )
        part['country'] = part['country'].fillna('Unknown').astype(str)
        part['agent'] = part['agent'].apply(self._format_agent)
        part['adr'] = (
            pd.to_numeric(part['adr'], errors='coerce')
            .fillna(0.0)
            .clip(lower=0.0, upper=self.adr_upper_limit_)
        )
        part['lead_time'] = (
            pd.to_numeric(part['lead_time'], errors='coerce')
            .fillna(0.0)
            .clip(lower=0.0)
        )

        month_num = part['arrival_date_month'].map(self.MONTH_MAP).fillna(1)
        part['arrival_month_sin'] = np.sin(2 * np.pi * month_num / 12)
        part['arrival_month_cos'] = np.cos(2 * np.pi * month_num / 12)
        part.drop(columns=['arrival_date_month'], inplace=True)

        part['arrival_date_year'] = part['arrival_date_year'].astype(str)
        part['total_nights'] = part['stays_in_week_nights'] + part['stays_in_weekend_nights']
        part['total_guests'] = part['adults'] + part['children'] + part['babies']
        part['room_changed'] = (part['reserved_room_type'] != part['assigned_room_type']).astype(int)
        part['has_prev_cancel'] = (part['previous_cancellations'] > 0).astype(int)
        part['has_agent'] = (part['agent'] != 'NoAgent').astype(int)
        part['lead_time_log'] = np.log1p(part['lead_time'])

        for col in ['country', 'agent']:
            allowed = self.common_cats_[col]
            part[col] = part[col].where(part[col].isin(allowed), 'Other')

        return part
