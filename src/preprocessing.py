"""Reusable, leak-free preprocessing and feature engineering for freight rate prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "log_distance",
    "inv_distance",
    "haversine_miles",
    "circuity_ratio",
    "delta_lat",
    "delta_lon",
    "abs_delta_lat",
    "abs_delta_lon",
    "bearing_sin",
    "bearing_cos",
    "mid_lat",
    "mid_lon",
    "manhattan_deg",
    "abs_weight",
    "weight_is_missing",
    "weight_was_negative",
    "weight_per_mile",
    "market_index",
    "market_index_is_missing",
    "day_of_week",
    "is_weekend",
    "day_of_month",
    "is_month_end",
    "day_of_year",
    "doy_sin",
    "doy_cos",
    "woy_sin",
    "woy_cos",
]

CATEGORICAL_FEATURES = ["equipment"]


def compute_haversine_miles(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Compute great-circle distance in statute miles."""
    radius_miles = 3958.8
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * radius_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def compute_bearing_sin_cos(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cyclical sin/cos encoding of initial compass bearing."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dlambda = np.radians(lon2 - lon1)
    y = np.sin(dlambda) * np.cos(phi2)
    x = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlambda)
    theta = np.arctan2(y, x)
    return np.sin(theta), np.cos(theta)


def identify_core_rows(df: pd.DataFrame, target_col: str = "posted_rate") -> pd.Series:
    """Flag non-outlier rows based on equipment-distance median rate-per-mile."""
    rpm = df[target_col] / df["distance"]
    dist_bins = pd.qcut(df["distance"], q=10, duplicates="drop")
    expected_rpm = df.groupby(["equipment", dist_bins], observed=False)[
        target_col
    ].transform(lambda s: (s / df.loc[s.index, "distance"]).median())
    ratio = rpm / expected_rpm
    return (ratio >= 0.55) & (ratio <= 1.80)


class FreightFeatureEngineer(BaseEstimator, TransformerMixin):
    """Fit city coordinate lookups on training data and build domain features without leakage."""

    def __init__(self, include_doy_raw: bool = True) -> None:
        self.include_doy_raw = include_doy_raw

    def fit(self, X: pd.DataFrame, y=None) -> "FreightFeatureEngineer":
        coord_cols_present = all(
            c in X.columns for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
        )
        self.city_coords_: dict[str, tuple[float, float]] = {}
        if coord_cols_present:
            p_df = X[["pickup", "pickup_lat", "pickup_lon"]].dropna().rename(
                columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
            )
            d_df = X[["delivery", "delivery_lat", "delivery_lon"]].dropna().rename(
                columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
            )
            combined = pd.concat([p_df, d_df], ignore_index=True)
            grouped = combined.groupby("city")[["lat", "lon"]].median()
            self.city_coords_ = {
                city: (float(row["lat"]), float(row["lon"])) for city, row in grouped.iterrows()
            }
            self.default_lat_ = float(combined["lat"].median())
            self.default_lon_ = float(combined["lon"].median())
        else:
            self.default_lat_ = 36.0
            self.default_lon_ = -88.0
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Fill missing coordinate columns if absent (e.g. december-chart-inputs.csv)
        for prefix, city_col in [("pickup", "pickup"), ("delivery", "delivery")]:
            lat_col, lon_col = f"{prefix}_lat", f"{prefix}_lon"
            if lat_col not in df.columns:
                df[lat_col] = df[city_col].map(
                    lambda c: self.city_coords_.get(c, (self.default_lat_, self.default_lon_))[0]
                )
            else:
                df[lat_col] = df[lat_col].fillna(
                    df[city_col].map(
                        lambda c: self.city_coords_.get(c, (self.default_lat_, self.default_lon_))[0]
                    )
                )
            if lon_col not in df.columns:
                df[lon_col] = df[city_col].map(
                    lambda c: self.city_coords_.get(c, (self.default_lat_, self.default_lon_))[1]
                )
            else:
                df[lon_col] = df[lon_col].fillna(
                    df[city_col].map(
                        lambda c: self.city_coords_.get(c, (self.default_lat_, self.default_lon_))[1]
                    )
                )

        if "market_index" not in df.columns:
            df["market_index"] = np.nan

        # Weight cleaning: sign-flip anomaly fix (abs) + missing/sign indicators
        raw_weight = pd.to_numeric(df["weight"], errors="coerce") if "weight" in df.columns else pd.Series(np.nan, index=df.index)
        df["weight_is_missing"] = raw_weight.isna().astype(float)
        df["weight_was_negative"] = (raw_weight < 0).fillna(False).astype(float)
        df["abs_weight"] = raw_weight.abs()
        df["weight_per_mile"] = df["abs_weight"] / np.maximum(df["distance"].astype(float), 1.0)

        # Market index missingness indicator
        mi = pd.to_numeric(df["market_index"], errors="coerce")
        df["market_index_is_missing"] = mi.isna().astype(float)
        df["market_index"] = mi

        # Distance & spatial features
        dist = np.maximum(pd.to_numeric(df["distance"], errors="coerce").to_numpy(dtype=float), 1.0)
        df["distance"] = dist
        df["log_distance"] = np.log(dist)
        df["inv_distance"] = 1.0 / dist

        p_lat = df["pickup_lat"].to_numpy(dtype=float)
        p_lon = df["pickup_lon"].to_numpy(dtype=float)
        d_lat = df["delivery_lat"].to_numpy(dtype=float)
        d_lon = df["delivery_lon"].to_numpy(dtype=float)

        hav = np.maximum(compute_haversine_miles(p_lat, p_lon, d_lat, d_lon), 1.0)
        df["haversine_miles"] = hav
        df["circuity_ratio"] = np.clip(dist / hav, 1.0, 5.0)
        df["delta_lat"] = d_lat - p_lat
        df["delta_lon"] = d_lon - p_lon
        df["abs_delta_lat"] = np.abs(df["delta_lat"])
        df["abs_delta_lon"] = np.abs(df["delta_lon"])
        b_sin, b_cos = compute_bearing_sin_cos(p_lat, p_lon, d_lat, d_lon)
        df["bearing_sin"] = b_sin
        df["bearing_cos"] = b_cos
        df["mid_lat"] = 0.5 * (p_lat + d_lat)
        df["mid_lon"] = 0.5 * (p_lon + d_lon)
        df["manhattan_deg"] = df["abs_delta_lat"] + df["abs_delta_lon"]

        # Calendar features
        dt = pd.to_datetime(df["date"])
        df["day_of_week"] = dt.dt.dayofweek.astype(float)
        df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(float)
        df["day_of_month"] = dt.dt.day.astype(float)
        df["is_month_end"] = (dt.dt.day >= 25).astype(float)
        doy = dt.dt.dayofyear.to_numpy(dtype=float)
        woy = dt.dt.isocalendar().week.to_numpy(dtype=float)
        df["day_of_year"] = doy if self.include_doy_raw else 0.0
        df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
        df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
        df["woy_sin"] = np.sin(2.0 * np.pi * woy / 52.18)
        df["woy_cos"] = np.cos(2.0 * np.pi * woy / 52.18)

        num_cols = [c for c in NUMERIC_FEATURES if self.include_doy_raw or c != "day_of_year"]
        return df[num_cols + CATEGORICAL_FEATURES]


def build_preprocessor(scale_numeric: bool = False, include_doy_raw: bool = True) -> Pipeline:
    """Create a scikit-learn preprocessing Pipeline (fitted strictly on training data)."""
    num_cols = [c for c in NUMERIC_FEATURES if include_doy_raw or c != "day_of_year"]
    num_steps: list[tuple[str, BaseEstimator]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    col_tx = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline(
        [
            ("features", FreightFeatureEngineer(include_doy_raw=include_doy_raw)),
            ("columns", col_tx),
        ]
    )
