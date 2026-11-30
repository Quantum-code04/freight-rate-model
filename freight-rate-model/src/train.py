"""Train the final model on all clean Jan-Oct data and write both prediction files."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from data import DATA, ROOT, load_clean
from model import TrendGBM


def december_inputs(train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """The chart file has no coordinates / market fields. Coordinates come from the
    city table; market_index is that day's mean over the validation loads (the best
    available estimate of the day's market); quote_signal is set to its median."""
    dec = pd.read_csv(DATA / "december_chart_inputs.csv")
    coords = pd.concat([
        train[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
        train[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    ]).drop_duplicates("city").set_index("city")
    X = dec.copy()
    X["date"] = pd.to_datetime(X["date"])
    X["pickup_lat"], X["pickup_lon"] = X["pickup"].map(coords.lat), X["pickup"].map(coords.lon)
    X["delivery_lat"], X["delivery_lon"] = X["delivery"].map(coords.lat), X["delivery"].map(coords.lon)
    X["market_index"] = X["date"].map(val.groupby("date")["market_index"].mean())
    X["quote_signal"] = val["quote_signal"].median()
    assert X.drop(columns="predicted_rate").notna().all().all(), "missing December inputs"
    return dec, X


def main():
    df, val = load_clean()
    train = df[~df.is_outlier]
    model = TrendGBM().fit(train)
    print(f"trend beta = {model.beta:.4f} log-points / year ({np.expm1(model.beta):.2%}/yr)")
    (ROOT / "outputs").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "outputs/model.joblib")

    # Validation predictions in template order
    pred = pd.Series(model.predict(val), index=val["load_id"])
    tmpl = pd.read_csv(DATA / "validation_predictions_template.csv")
    tmpl["predicted_rate"] = tmpl["load_id"].map(pred).round(2)
    assert tmpl["predicted_rate"].notna().all() and (tmpl["predicted_rate"] > 0).all()
    tmpl[["load_id", "predicted_rate"]].to_csv(ROOT / "validation_predictions.csv", index=False)
    print("wrote validation_predictions.csv", tmpl["predicted_rate"].describe().round(2).to_dict())

    # Fixed December chart inputs (filled in place, original 7 columns)
    dec, X = december_inputs(df, val)
    dec["predicted_rate"] = np.round(model.predict(X), 2)
    dec.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print(dec[["date", "predicted_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
