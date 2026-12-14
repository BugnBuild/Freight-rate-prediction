# Freight Rate Prediction

Predicts `posted_rate` for truckload freight. Backtested on forward-in-time folds: **~1.8% MAPE, ~$43 MAE**.

## Quick start

```bash
python -m pip install -r requirements.txt
python src/train.py                       # backtest + final model + writes both prediction files
python score.py --predictions validation_predictions.csv \
                --december-predictions data/december_chart_inputs.csv
```

Running `train.py` takes about 1.5 minutes on a laptop CPU. It writes:

| Output | What it is |
|---|---|
| `validation_predictions.csv` | `load_id,predicted_rate` for all 12,000 validation loads |
| `data/december_chart_inputs.csv` | `predicted_rate` filled for the 31 fixed December rows |
| `outputs/backtest_metrics.json` | per-fold metrics and fitted market-level coefficients |
| `scorer_results/candidate_december.png` | December chart (made by `score.py`) |

`python src/compare_models.py` reproduces the model comparison from the report.

## Layout

```
data/                 input CSVs (train_test, validation, template, december_chart_inputs)
src/features.py       cleaning, feature engineering, label-outlier detection, daily market table
src/model.py          two-stage model (linear market level + LightGBM load effects)
src/train.py          forward-chaining backtest, final fit, prediction files
src/compare_models.py exploratory comparison of naive model variants
score.py              provided scorer
```

## Approach in brief

1. **Cleaning:** 677 corrupted labels (rate-per-mile 2–5× or 0.2–0.6× the lane median) are removed from training. Negative weights are sign flips, so they're made positive. Weights clipped at 47,500 get a flag. Missing weights are filled with the median. Missing `market_index` values are filled with that day's mean, because the index is a market-wide daily value.
2. **Validation split:** the target loads are Nov–Dec 2025, after all labeled data (Jan–Oct). So validation uses expanding-window forward folds (test Jul, Aug, Sep–Oct). A random split would report ~1.1% MAPE, which is falsely optimistic: it can learn each day's market level from other loads on the same day.
3. **Model:** log rate-per-mile = **market level** + **load effects**.
   - Market level: a linear function of `market_index`, the day's average `quote_signal`, and a monthly trend. Being linear, it extrapolates sensibly into Nov–Dec.
   - Load effects: LightGBM on lane, equipment, distance, coordinates and weight.
   - The two stages are fit alternately. The final model averages 3 seeds.
4. **`quote_signal` per load is dropped.** Its correlation with rate flips sign from month to month, so it's unreliable. Its daily average is stable and is used.
5. **December chart:** the input rows have no market columns. The model takes each December date's market-wide `market_index` and `quote_signal` averages from `validation.csv` (feature columns only; no labels involved).
