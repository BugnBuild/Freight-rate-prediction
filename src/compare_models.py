"""Exploratory model comparison on a forward-in-time holdout (train Jan-Aug, test Sep-Oct).

Shows why naive use of market_index / quote_signal in a tree model fails out of time.
Run: python src/compare_models.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).parent))
from features import FEATURES, add_features, clean_features, flag_label_outliers  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"


def metrics(y, p):
    return dict(MAE=np.mean(np.abs(y - p)), MAPE=np.mean(np.abs(y - p) / y) * 100,
                RMSE=np.sqrt(np.mean((y - p) ** 2)))


def main():
    raw = pd.read_csv(DATA / "train_test.csv")
    df = add_features(clean_features(raw))
    df["outlier"] = flag_label_outliers(df)
    tr = df[df.date < "2025-09-01"]
    va = df[df.date >= "2025-09-01"]
    clean_va = va[~va.outlier]
    print(f"train {len(tr)} | holdout {len(va)} | holdout outliers {va.outlier.sum()}")

    params = dict(learning_rate=0.03, num_leaves=63, min_child_samples=20, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, n_estimators=3000, verbose=-1)
    results = {}

    def fit(name, train, objective="regression", feats=FEATURES, target="log"):
        y = np.log(train.posted_rate) if target == "log" else train.posted_rate / train.distance
        m = lgb.LGBMRegressor(objective=objective, **params)
        yv = np.log(clean_va.posted_rate) if target == "log" else clean_va.posted_rate / clean_va.distance
        m.fit(train[feats], y, eval_set=[(clean_va[feats], yv)],
              callbacks=[lgb.early_stopping(200, verbose=False)])
        raw_p = m.predict(va[feats])
        p = np.exp(raw_p) if target == "log" else raw_p * va.distance
        results[name] = {**{f"clean_{k}": v for k, v in metrics(clean_va.posted_rate, p[~va.outlier.values]).items()},
                         "all_MAE": metrics(va.posted_rate, p)["MAE"], "iters": m.best_iteration_}
        return m

    # Baseline: lane x equipment median rate-per-mile * distance
    rpm = (tr.posted_rate / tr.distance).groupby([tr.lane.astype(str), tr.equipment.astype(str)], observed=True).median()
    key = list(zip(va.lane.astype(str), va.equipment.astype(str)))
    eq = (tr.posted_rate / tr.distance).groupby(tr.equipment.astype(str)).median()
    base = np.array([rpm.get(k, eq[k[1]]) for k in key]) * va.distance.values
    results["baseline lane rpm"] = {"clean_" + k: v for k, v in metrics(clean_va.posted_rate, base[~va.outlier.values]).items()}

    # Linear model on log-rate (clean labels)
    trc = tr[~tr.outlier]
    X = lambda d: pd.get_dummies(d[["equipment", "pickup", "delivery"]].astype(str)).assign(
        ld=d.log_distance, w=d.weight / 1e4, mi=d.market_index, qs=d.quote_signal, cap=d.weight_capped)
    Xtr, Xva = X(trc), X(va).reindex(columns=X(trc).columns, fill_value=0)
    r = Ridge(alpha=1.0).fit(Xtr, np.log(trc.posted_rate))
    p = np.exp(r.predict(Xva))
    results["ridge log-rate"] = {"clean_" + k: v for k, v in metrics(clean_va.posted_rate, p[~va.outlier.values]).items()}

    fit("lgbm L2 raw labels", tr)
    fit("lgbm huber raw labels", tr, objective="huber")
    fit("lgbm L2 outliers removed", trc)
    fit("lgbm L1 outliers removed", trc, objective="l1")
    fit("lgbm L2 rpm target, clean", trc, target="rpm")
    fit("lgbm L2 clean, no market feats", trc, feats=[f for f in FEATURES if f not in ("market_index", "quote_signal")])
    fit("lgbm L2 clean, no quote_signal", trc, feats=[f for f in FEATURES if f != "quote_signal"])

    print(pd.DataFrame(results).T.round(2).to_string())


if __name__ == "__main__":
    main()
