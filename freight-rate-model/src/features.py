"""Data cleaning and feature engineering shared by training and inference."""
from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]

FEATURES = [
    "distance", "log_distance", "haversine", "circuity",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "equipment_code", "weight", "market_index", "quote_signal", "dayofweek",
]
CATEGORICAL = [FEATURES.index("equipment_code")]


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(h))


def clean(df: pd.DataFrame, daily_market: pd.Series | None = None) -> pd.DataFrame:
    """Fix known data-quality issues. Never drops rows (safe for inference)."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    # ~0.6% of weights are negative with the same magnitude range as positives -> sign error.
    out["weight"] = out["weight"].abs()
    # market_index is ~95% a daily market signal; fill gaps with that day's mean.
    if daily_market is not None and "market_index" in out:
        fill = out["date"].map(daily_market)
        out["market_index"] = out["market_index"].fillna(fill)
    return out


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    allf = pd.concat([f[["date", "market_index"]] for f in frames])
    allf["date"] = pd.to_datetime(allf["date"])
    return allf.groupby("date")["market_index"].mean()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["distance"] = df["distance"]
    X["log_distance"] = np.log(df["distance"])
    X["haversine"] = haversine_miles(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
    X["circuity"] = df["distance"] / X["haversine"].clip(lower=1)
    for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "weight", "market_index", "quote_signal"]:
        X[c] = df[c]
    X["equipment_code"] = df["equipment"].map({e: i for i, e in enumerate(EQUIPMENT)})
    X["dayofweek"] = df["date"].dt.dayofweek
    return X[FEATURES]
