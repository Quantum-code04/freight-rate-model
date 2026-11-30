# Freight Rate Prediction

Predicts `posted_rate` for truck loads with a gradient-boosted tree model on
log(rate per mile) plus a linear time trend (`TrendGBM`).

## Setup

```bash
python -m pip install -r requirements.txt
```

Data files go in `data/`: `train_test.csv`, `validation.csv`,
`validation_predictions_template.csv`, `december_chart_inputs.csv`.

## Run

```bash
python src/experiment.py   # validation experiments -> outputs/validation_metrics.json (~1.5 min)
python src/train.py        # final model -> validation_predictions.csv + fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Code

| File | Purpose |
|---|---|
| `src/features.py` | cleaning (negative weights, missing market_index) and features |
| `src/data.py` | loading + out-of-fold label-outlier flagging |
| `src/model.py` | `TrendGBM`: HistGradientBoosting on log(rate/mile) + linear trend estimated by double-ML |
| `src/experiment.py` | forward-time, second-fold and unseen-city validation, baseline comparison |
| `src/train.py` | final fit on all clean Jan–Oct data, writes predictions |

## Results (train Jan–Aug, test Sep–Oct, clean rows)

| Model | MAE ($) | MAPE |
|---|---|---|
| Rate-per-mile baseline | 83.0 | 3.83% |
| GBM on log(rate) | 83.5 | 3.55% |
| GBM on log(rate/mile), no trend | 77.0 | 3.02% |
| **TrendGBM (final)** | **38.3** | **1.56%** |

Unseen-city test (8 cities held out entirely): MAE $43.5, MAPE 1.73%.
