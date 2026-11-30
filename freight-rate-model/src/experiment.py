"""Validation experiments.

Split strategy (the final validation set is Nov-Dec 2025, i.e. strictly after the
Jan-Oct training data, and contains 8 cities never seen in training):
  1. Forward time split: train Jan-Aug, test Sep-Oct.
  2. Second forward fold: train Jan-Jul, test Aug-Oct (stability check).
  3. Unseen-city + time: hold out 8 random cities entirely, test on Sep-Oct loads touching them.
Metrics are reported on the clean test rows (label outliers removed) and on all rows.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from data import load_clean
from features import build_features
from model import TrendGBM, make_gbm

ROOT = Path(__file__).resolve().parents[1]


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "MAPE_%": float(np.mean(np.abs(err) / y_true) * 100),
            "bias_%": float(np.mean(np.log(y_pred / y_true)) * 100), "n": int(len(y_true))}


def baseline_rpm(tr, te):
    """Median rate-per-mile by equipment x distance band."""
    band = lambda d: pd.cut(d["distance"], [0, 250, 500, 1000, 1500, 2500, 5000])
    rpm = (tr["posted_rate"] / tr["distance"]).groupby([tr["equipment"], band(tr)], observed=True).median()
    return np.array([rpm.get(k, rpm.median()) for k in zip(te["equipment"], band(te))]) * te["distance"].to_numpy()


def ridge(tr, te):
    f = lambda X: pd.get_dummies(X.fillna(X.median()), columns=["equipment_code"]).astype(float)
    A = f(build_features(tr)); B = f(build_features(te)).reindex(columns=A.columns, fill_value=0)
    return np.exp(Ridge(1.0).fit(A, np.log(tr["posted_rate"])).predict(B))


def plain_gbm(tr, te):
    return np.exp(make_gbm().fit(build_features(tr), np.log(tr["posted_rate"])).predict(build_features(te)))


MODELS = {
    "baseline_rpm": baseline_rpm,
    "ridge_log": ridge,
    "gbm_log_rate": plain_gbm,
    "gbm_log_rpm_no_trend": lambda tr, te: TrendGBM(use_trend=False).fit(tr).predict(te),
    "trend_gbm (final)": lambda tr, te: TrendGBM().fit(tr).predict(te),
}


def evaluate(tr, te, name, results, models=MODELS):
    for model_name, fn in models.items():
        p = fn(tr, te)
        clean = ~te["is_outlier"].to_numpy()
        results[f"{name} | {model_name} | clean"] = metrics(te["posted_rate"][clean], p[clean])
        results[f"{name} | {model_name} | all"] = metrics(te["posted_rate"], p)


def main():
    df, _ = load_clean()
    print(f"label outliers flagged: {df.is_outlier.sum()} ({df.is_outlier.mean():.2%})")
    results = {}
    keep = ~df.is_outlier

    tr, te = df[(df.date < "2025-09-01") & keep], df[df.date >= "2025-09-01"]
    evaluate(tr, te, "A: train Jan-Aug / test Sep-Oct", results)
    final_only = {"trend_gbm (final)": MODELS["trend_gbm (final)"]}
    evaluate(df[(df.date < "2025-09-01")], te, "A: same, NO outlier removal", results, final_only)

    tr, te = df[(df.date < "2025-08-01") & keep], df[df.date >= "2025-08-01"]
    evaluate(tr, te, "B: train Jan-Jul / test Aug-Oct", results, final_only)

    cities = np.random.default_rng(0).choice(sorted(df.pickup.unique()), 8, replace=False)
    touch = df.pickup.isin(cities) | df.delivery.isin(cities)
    tr, te = df[~touch & (df.date < "2025-09-01") & keep], df[touch & (df.date >= "2025-09-01")]
    evaluate(tr, te, "C: unseen 8 cities + Sep-Oct", results, final_only)

    for k, v in results.items():
        print(f"{k:62s} MAE={v['MAE']:7.2f} RMSE={v['RMSE']:8.2f} MAPE={v['MAPE_%']:5.2f}% bias={v['bias_%']:+5.2f}% n={v['n']}")
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs/validation_metrics.json").write_text(json.dumps(results, indent=2))
    print("held-out cities:", list(cities))


if __name__ == "__main__":
    main()
