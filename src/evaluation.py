"""Evaluation metrics and validation helpers for freight rate regression."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and R^2."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-6))) * 100.0)
    return {"mae": mae, "rmse": rmse, "mape_pct": mape, "r2": r2}


def expanding_time_folds(dates: pd.Series) -> list[tuple[str, pd.Series, pd.Series]]:
    """Return 3 expanding-window chronological folds (2-month validation windows)."""
    dt = pd.to_datetime(dates)
    return [
        ("Fold1_MayJun", dt < "2025-05-01", (dt >= "2025-05-01") & (dt < "2025-07-01")),
        ("Fold2_JulAug", dt < "2025-07-01", (dt >= "2025-07-01") & (dt < "2025-09-01")),
        ("Fold3_SepOct", dt < "2025-09-01", dt >= "2025-09-01"),
    ]


def unseen_city_split(
    df: pd.DataFrame, n_cities: int = 8, seed: int = 42
) -> tuple[pd.Series, pd.Series, list[str]]:
    """Hold out n_cities completely from training to test spatial generalization."""
    rng = np.random.default_rng(seed)
    cities = sorted(df["pickup"].unique())
    held_cities = sorted(rng.choice(cities, size=n_cities, replace=False).tolist())
    held_set = set(held_cities)
    val_mask = df["pickup"].isin(held_set) | df["delivery"].isin(held_set)
    train_mask = ~val_mask
    return train_mask, val_mask, held_cities
