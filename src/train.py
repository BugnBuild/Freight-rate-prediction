"""End-to-end pipeline: backtest, train final model, write both prediction files.

Usage (from repo root):
    python src/train.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import add_features, attach_coordinates, build_daily_market, clean_features, flag_label_outliers  # noqa: E402
from model import Ensemble, TwoStageModel  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"

# Forward-chaining folds: train on everything before `start`, test on [start, end).
FOLDS = [("2025-07-01", "2025-08-01"), ("2025-08-01", "2025-09-01"), ("2025-09-01", "2025-11-01")]


def evaluate(y, p):
    err = np.abs(y - p)
    return {"MAE": float(err.mean()), "MAPE_%": float((err / y).mean() * 100),
            "RMSE": float(np.sqrt((err ** 2).mean())), "bias_%": float(((p - y) / y).mean() * 100)}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    raw_train = pd.read_csv(DATA / "train_test.csv")
    raw_val = pd.read_csv(DATA / "validation.csv")
    december = pd.read_csv(DATA / "december_chart_inputs.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")

    market = build_daily_market(raw_train, raw_val)
    train = add_features(clean_features(raw_train, market))
    train["label_outlier"] = flag_label_outliers(train)
    print(f"Training rows: {len(train):,} | corrupted labels removed: {train.label_outlier.sum():,}")

    # ---- Backtest ----
    report = {"folds": []}
    for start, end in FOLDS:
        tr = train[(train.date < start) & ~train.label_outlier]
        te = train[(train.date >= start) & (train.date < end)]
        clean = ~te.label_outlier.to_numpy()
        p = TwoStageModel().fit(tr).predict(te)
        fold = {"train_until": start, "test": f"{start}..{end}", "n_train": len(tr), "n_test": int(clean.sum()),
                **evaluate(te.posted_rate.to_numpy()[clean], p[clean])}
        report["folds"].append(fold)
        print(f"  fold test {start[:7]}: MAPE {fold['MAPE_%']:.2f}%  MAE ${fold['MAE']:.1f}  bias {fold['bias_%']:+.2f}%")
    report["mean_MAPE_%"] = float(np.mean([f["MAPE_%"] for f in report["folds"]]))
    report["mean_MAE"] = float(np.mean([f["MAE"] for f in report["folds"]]))

    # ---- Final model on all clean Jan-Oct data ----
    final = Ensemble().fit(train[~train.label_outlier])
    coef = final.models[0].level_coef
    report["level_coefficients"] = dict(zip(["intercept", "market_index", "per_month_trend", "qs_day"],
                                            map(float, coef)))

    val = add_features(clean_features(raw_val, market))
    val["predicted_rate"] = final.predict(val).round(2)
    preds = template[["load_id"]].merge(val[["load_id", "predicted_rate"]], on="load_id", how="left")
    assert preds.predicted_rate.notna().all() and len(preds) == 12_000
    preds.to_csv(ROOT / "validation_predictions.csv", index=False)

    dec = attach_coordinates(december.drop(columns="predicted_rate"), raw_train)
    dec_feats = add_features(clean_features(dec.assign(quote_signal=np.nan), market))
    december["predicted_rate"] = final.predict(dec_feats).round(2)
    december.to_csv(DATA / "december_chart_inputs.csv", index=False)

    (OUT / "backtest_metrics.json").write_text(json.dumps(report, indent=2))
    print(f"Backtest mean MAPE {report['mean_MAPE_%']:.2f}% | wrote validation_predictions.csv and december_chart_inputs.csv")


if __name__ == "__main__":
    main()
