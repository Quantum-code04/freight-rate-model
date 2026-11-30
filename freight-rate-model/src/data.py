"""Load and clean the data; flag label outliers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from features import build_features, clean, daily_market_index
from model import make_gbm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTLIER_LOG_THRESHOLD = 0.4  # |log(actual/expected)| > 0.4  ->  off by more than ~x1.5


def flag_outliers(df: pd.DataFrame) -> pd.Series:
    """~1.4% of posted_rate values are off by ~x3-4 or ~x0.25 (keying/unit errors).
    Flag them with out-of-fold residuals from a quick GBM on log(rate/mile)."""
    X = build_features(df)
    y = np.log(df["posted_rate"] / df["distance"]).to_numpy()
    fold = np.arange(len(df)) % 5
    resid = np.zeros(len(df))
    for k in range(5):
        m = make_gbm(300).fit(X[fold != k], y[fold != k])
        resid[fold == k] = y[fold == k] - m.predict(X[fold == k])
    return pd.Series(np.abs(resid) > OUTLIER_LOG_THRESHOLD, index=df.index)


def load_clean():
    raw = pd.read_csv(DATA / "train_test.csv")
    val = pd.read_csv(DATA / "validation.csv")
    dm = daily_market_index(raw, val)
    df = clean(raw, dm)
    df["is_outlier"] = flag_outliers(df)
    return df, clean(val, dm)
