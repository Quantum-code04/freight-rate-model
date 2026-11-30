"""TrendGBM: gradient-boosted trees for lane/market effects + a linear time trend.

log(rate / mile) = GBM(load features) + beta * years_since_2025-01-01

Tree models cannot extrapolate in time, and the validation period (Nov-Dec 2025)
lies after all training data. Exploration showed a steady ~5%/year upward drift in
rates that is *not* explained by market_index. A plain GBM confounds this drift
with market_index (Jan and Sep-Oct both have a low index) and under-predicts the
future by ~4%. We estimate beta with a partially-linear (Robinson / double-ML)
regression, then fit the GBM on the de-trended target.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from features import CATEGORICAL, build_features

T0 = pd.Timestamp("2025-01-01")


def make_gbm(max_iter=1500, loss="absolute_error", seed=0):
    return HistGradientBoostingRegressor(
        loss=loss, learning_rate=0.05, max_iter=max_iter, max_leaf_nodes=31,
        min_samples_leaf=30, l2_regularization=1.0, categorical_features=CATEGORICAL,
        random_state=seed,
    )


def years(dates: pd.Series) -> np.ndarray:
    return ((pd.to_datetime(dates) - T0).dt.days / 365.0).to_numpy()


class TrendGBM:
    def __init__(self, use_trend: bool = True, max_iter: int = 1500):
        self.use_trend = use_trend
        self.max_iter = max_iter
        self.beta = 0.0

    def fit(self, df: pd.DataFrame) -> "TrendGBM":
        X = build_features(df)
        y = np.log(df["posted_rate"] / df["distance"]).to_numpy()
        t = years(df["date"])
        if self.use_trend:
            # Date-blocked folds (weeks) so same-day market_index can't leak t.
            fold = (pd.to_datetime(df["date"]).dt.dayofyear.to_numpy() // 7) % 5
            y_hat, t_hat = np.zeros_like(y), np.zeros_like(t)
            for k in range(5):
                tr, te = fold != k, fold == k
                y_hat[te] = make_gbm(500).fit(X[tr], y[tr]).predict(X[te])
                t_hat[te] = make_gbm(300, "squared_error").fit(X[tr], t[tr]).predict(X[te])
            ry, rt = y - y_hat, t - t_hat
            self.beta = float(np.sum(ry * rt) / np.sum(rt ** 2))
        self.gbm = make_gbm(self.max_iter).fit(X, y - self.beta * t)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        log_rpm = self.gbm.predict(build_features(df)) + self.beta * years(df["date"])
        return np.exp(log_rpm) * df["distance"].to_numpy()
