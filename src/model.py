"""Two-stage freight-rate model.

Stage 1 (market level): log rate-per-mile has a market-wide daily level that is
linear in market_index, the day's average quote_signal and a slow time trend. A linear model extrapolates this
sensibly into future months, which tree models cannot.

Stage 2 (load effects): a LightGBM model on the residual log rate learns lane,
equipment, distance, weight and coordinate effects.

prediction = exp(level(market_index, t) + gbm(load features)) * distance
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

ORIGIN = pd.Timestamp("2025-01-01")

GBM_FEATURES = [
    "pickup", "delivery", "equipment", "lane",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "lat_delta", "lon_delta",
    "distance", "log_distance", "haversine", "circuity",
    "weight", "weight_capped",
]

GBM_PARAMS = dict(
    objective="regression", learning_rate=0.03, num_leaves=31, min_child_samples=20,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1,
)


def months_since_origin(dates: pd.Series) -> np.ndarray:
    return ((pd.to_datetime(dates) - ORIGIN).dt.days / 30.0).to_numpy()


@dataclass
class TwoStageModel:
    n_estimators: int = 600
    n_rounds: int = 3          # alternating fits of level and GBM
    seed: int = 0
    level_coef: np.ndarray = field(default=None)
    gbm: lgb.LGBMRegressor = field(default=None)

    def _level_X(self, df):
        return np.c_[np.ones(len(df)), df["market_index"].to_numpy(), months_since_origin(df["date"]),
                     df["qs_day"].to_numpy()]

    def fit(self, df: pd.DataFrame) -> "TwoStageModel":
        y = np.log(df["posted_rate"].to_numpy() / df["distance"].to_numpy())
        Xl = self._level_X(df)
        gbm_part = np.zeros(len(df))
        for _ in range(self.n_rounds):
            self.level_coef = np.linalg.lstsq(Xl, y - gbm_part, rcond=None)[0]
            resid = y - Xl @ self.level_coef
            self.gbm = lgb.LGBMRegressor(n_estimators=self.n_estimators, random_state=self.seed, **GBM_PARAMS)
            self.gbm.fit(df[GBM_FEATURES], resid)
            gbm_part = self.gbm.predict(df[GBM_FEATURES])
        return self

    def predict_log_rpm(self, df: pd.DataFrame) -> np.ndarray:
        return self._level_X(df) @ self.level_coef + self.gbm.predict(df[GBM_FEATURES])

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log_rpm(df)) * df["distance"].to_numpy()


class Ensemble:
    """Average of several seeds for stability."""

    def __init__(self, seeds=(0, 1, 2), **kw):
        self.models = [TwoStageModel(seed=s, **kw) for s in seeds]

    def fit(self, df):
        for m in self.models:
            m.fit(df)
        return self

    def predict(self, df):
        return np.exp(np.mean([m.predict_log_rpm(df) for m in self.models], axis=0)) * df["distance"].to_numpy()
