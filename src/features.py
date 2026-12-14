"""Cleaning and feature engineering shared by training and inference."""
from __future__ import annotations

import numpy as np
import pandas as pd

EARTH_RADIUS_MI = 3958.8
CAT_COLS = ["pickup", "delivery", "equipment", "lane"]


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(a))


def attach_coordinates(df: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Add pickup/delivery lat-lon from the city lookup in the training data (each city has one coordinate pair)."""
    coords = pd.concat([
        reference[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
        reference[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    ]).drop_duplicates("city").set_index("city")
    out = df.copy()
    for side in ("pickup", "delivery"):
        out[f"{side}_lat"] = out[side].map(coords["lat"])
        out[f"{side}_lon"] = out[side].map(coords["lon"])
    return out


def build_daily_market(*frames: pd.DataFrame) -> pd.DataFrame:
    """Per-date market table (mean market_index and mean quote_signal).

    Both are market-wide daily signals. Built from feature columns only (no labels),
    so it can combine train and validation inputs and be reused for the December
    chart rows, which ship without these columns.
    """
    allf = pd.concat([f[["date", "market_index", "quote_signal"]] for f in frames], ignore_index=True)
    allf["date"] = pd.to_datetime(allf["date"])
    return allf.groupby("date").agg(mi_day=("market_index", "mean"), qs_day=("quote_signal", "mean"))


def clean_features(df: pd.DataFrame, daily_market: pd.DataFrame | None = None) -> pd.DataFrame:
    """Fix feature-level data-quality problems (applies to train, validation and December)."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])

    # Weight: negative values are sign-flipped entries; 47,500 is a clipping ceiling.
    w = pd.to_numeric(out["weight"], errors="coerce")
    out["weight_was_negative"] = (w < 0).astype(int)
    out["weight_capped"] = (w >= 47_500).astype(int)
    out["weight_missing"] = w.isna().astype(int)
    w = w.abs()
    out["weight"] = w.fillna(w.median() if w.notna().any() else 31_500.0)

    # market_index is a market-wide daily value: fill gaps with that day's mean.
    if "market_index" not in out:
        out["market_index"] = np.nan
    out["market_index_missing"] = out["market_index"].isna().astype(int)
    day_mean = out.groupby("date")["market_index"].transform("mean")
    out["market_index"] = out["market_index"].fillna(day_mean)
    if daily_market is not None:
        out["market_index"] = out["market_index"].fillna(out["date"].map(daily_market["mi_day"]))
        out["qs_day"] = out["date"].map(daily_market["qs_day"])
    else:
        out["qs_day"] = out.groupby("date")["quote_signal"].transform("mean")
    if out["market_index"].isna().any() or out["qs_day"].isna().any():
        raise ValueError("market signals unavailable for some dates")
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["lane"] = out["pickup"] + "->" + out["delivery"]
    out["haversine"] = haversine(out["pickup_lat"], out["pickup_lon"], out["delivery_lat"], out["delivery_lon"])
    out["circuity"] = out["distance"] / out["haversine"].clip(lower=1)
    out["log_distance"] = np.log(out["distance"])
    out["day_of_week"] = out["date"].dt.dayofweek
    out["day_of_month"] = out["date"].dt.day
    out["month"] = out["date"].dt.month
    out["lat_delta"] = out["delivery_lat"] - out["pickup_lat"]
    out["lon_delta"] = out["delivery_lon"] - out["pickup_lon"]
    for c in CAT_COLS:
        out[c] = out[c].astype("category")
    return out


FEATURES = [
    "pickup", "delivery", "equipment", "lane",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "lat_delta", "lon_delta",
    "distance", "log_distance", "haversine", "circuity",
    "weight", "weight_capped", "weight_was_negative",
    "market_index", "quote_signal",
]


def flag_label_outliers(df: pd.DataFrame, low: float = 0.7, high: float = 1.6) -> pd.Series:
    """Rates far from their lane/equipment rate-per-mile median are corrupted labels."""
    rpm = df["posted_rate"] / df["distance"]
    key = [df["pickup"].astype(str), df["delivery"].astype(str), df["equipment"].astype(str)]
    med = rpm.groupby(key).transform("median")
    # fall back to equipment-level median for sparse lanes
    eq_med = rpm.groupby(df["equipment"].astype(str)).transform("median")
    count = rpm.groupby(key).transform("size")
    ref = med.where(count >= 5, eq_med)
    rel = rpm / ref
    return (rel < low) | (rel > high)
