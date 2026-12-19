"""Focused hyperparameter tuning with expanding-window chronological cross-validation."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import ParameterSampler

from src.evaluation import expanding_time_folds, regression_metrics, unseen_city_split
from src.preprocessing import build_preprocessor, identify_core_rows

ROOT = Path(__file__).resolve().parents[1]


def evaluate_params(
    df: pd.DataFrame,
    is_core: pd.Series,
    folds: list[tuple[str, pd.Series, pd.Series]],
    model_family: str,
    params: dict,
    train_core_only: bool,
) -> dict:
    """Evaluate a parameter configuration across all 3 expanding-window folds."""
    t0 = time.perf_counter()
    fold_all = []
    fold_core = []

    for _, tr_m, va_m in folds:
        tr_df = df[tr_m & is_core] if train_core_only else df[tr_m]
        va_df = df[va_m]
        va_core_sub = is_core[va_m].to_numpy()

        prep = build_preprocessor(scale_numeric=False, include_doy_raw=True)
        X_tr = prep.fit_transform(tr_df.drop(columns=["posted_rate"]))
        X_va = prep.transform(va_df.drop(columns=["posted_rate"]))
        y_tr = (tr_df["posted_rate"] / tr_df["distance"]).to_numpy()

        if model_family == "HGB":
            model = HistGradientBoostingRegressor(random_state=42, **params)
        elif model_family == "LGBM":
            model = LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1, **params)
        else:
            raise ValueError(f"Unknown model family: {model_family}")

        model.fit(X_tr, y_tr)
        p_va = model.predict(X_va) * va_df["distance"].to_numpy()
        y_va = va_df["posted_rate"].to_numpy()

        fold_all.append(regression_metrics(y_va, p_va))
        fold_core.append(regression_metrics(y_va[va_core_sub], p_va[va_core_sub]))

    elapsed = time.perf_counter() - t0
    return {
        "model_family": model_family,
        "train_core_only": train_core_only,
        "params_json": json.dumps(params, sort_keys=True),
        "cv_all_mae": float(np.mean([m["mae"] for m in fold_all])),
        "cv_all_rmse": float(np.mean([m["rmse"] for m in fold_all])),
        "cv_core_mae": float(np.mean([m["mae"] for m in fold_core])),
        "cv_core_rmse": float(np.mean([m["rmse"] for m in fold_core])),
        "cv_core_r2": float(np.mean([m["r2"] for m in fold_core])),
        "sep_oct_all_mae": fold_all[-1]["mae"],
        "sep_oct_all_rmse": fold_all[-1]["rmse"],
        "sep_oct_core_mae": fold_core[-1]["mae"],
        "sep_oct_core_rmse": fold_core[-1]["rmse"],
        "time_s": round(elapsed, 2),
    }


def main() -> None:
    df = pd.read_csv(ROOT / "train-test.csv")
    df["date"] = pd.to_datetime(df["date"])
    is_core = identify_core_rows(df, "posted_rate")
    folds = expanding_time_folds(df["date"])

    hgb_space = {
        "loss": ["absolute_error", "squared_error"],
        "learning_rate": [0.03, 0.05, 0.08],
        "max_iter": [300, 500],
        "max_leaf_nodes": [31, 63, 95],
        "min_samples_leaf": [20, 40, 80],
        "l2_regularization": [0.0, 0.5, 2.0],
    }
    lgbm_space = {
        "objective": ["regression_l1", "huber", "regression"],
        "n_estimators": [350, 550, 750],
        "learning_rate": [0.03, 0.05, 0.08],
        "num_leaves": [31, 63, 95],
        "min_child_samples": [20, 40, 80],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "reg_lambda": [0.0, 1.0, 5.0],
    }

    hgb_samples = list(ParameterSampler(hgb_space, n_iter=10, random_state=42))
    lgbm_samples = list(ParameterSampler(lgbm_space, n_iter=12, random_state=42))

    rows = []
    for i, p in enumerate(hgb_samples, 1):
        core_only = p["loss"] == "squared_error"
        res = evaluate_params(df, is_core, folds, "HGB", p, train_core_only=core_only)
        rows.append(res)
        print(
            f"[HGB  {i:2d}/10] core={core_only} | CV_Core MAE={res['cv_core_mae']:.2f} RMSE={res['cv_core_rmse']:.2f} | SepOct_Core MAE={res['sep_oct_core_mae']:.2f} | {res['time_s']:.1f}s"
        )

    for i, p in enumerate(lgbm_samples, 1):
        core_only = p["objective"] == "regression"
        if p["objective"] == "huber":
            p = {**p, "alpha": 0.15}
        res = evaluate_params(df, is_core, folds, "LGBM", p, train_core_only=core_only)
        rows.append(res)
        print(
            f"[LGBM {i:2d}/12] core={core_only} | CV_Core MAE={res['cv_core_mae']:.2f} RMSE={res['cv_core_rmse']:.2f} | SepOct_Core MAE={res['sep_oct_core_mae']:.2f} | {res['time_s']:.1f}s"
        )

    res_df = pd.DataFrame(rows).sort_values("cv_core_rmse")
    out_path = ROOT / "reports" / "tuning_results.csv"
    res_df.to_csv(out_path, index=False)
    print(f"\nSaved tuning results to {out_path}")
    print("Top 5 configurations by CV_Core RMSE:")
    print(
        res_df.head(5)[
            ["model_family", "train_core_only", "cv_all_mae", "cv_all_rmse", "cv_core_mae", "cv_core_rmse", "sep_oct_core_mae", "params_json"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
