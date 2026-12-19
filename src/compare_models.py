"""Benchmark baseline and candidate regression models using chronological and unseen-city validation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge

from src.evaluation import expanding_time_folds, regression_metrics, unseen_city_split
from src.preprocessing import build_preprocessor, identify_core_rows

ROOT = Path(__file__).resolve().parents[1]


def evaluate_candidate(
    df: pd.DataFrame,
    is_core: pd.Series,
    folds: list[tuple[str, pd.Series, pd.Series]],
    city_split: tuple[pd.Series, pd.Series, list[str]],
    name: str,
    make_model: Callable[[], object],
    scale_numeric: bool = False,
    target_mode: str = "rpm",
    train_core_only: bool = True,
    include_doy_raw: bool = True,
) -> dict[str, float | str]:
    """Evaluate a candidate across expanding-window CV folds and unseen-city stress split."""
    t0 = time.perf_counter()
    fold_all = []
    fold_core = []
    train_rmse_list = []

    for _, tr_m, va_m in folds:
        tr_df = df[tr_m & is_core] if train_core_only else df[tr_m]
        va_df = df[va_m]
        va_core_sub = is_core[va_m].to_numpy()

        prep = build_preprocessor(scale_numeric=scale_numeric, include_doy_raw=include_doy_raw)
        X_tr = prep.fit_transform(tr_df.drop(columns=["posted_rate"]))
        X_va = prep.transform(va_df.drop(columns=["posted_rate"]))

        y_tr = (
            (tr_df["posted_rate"] / tr_df["distance"]).to_numpy()
            if target_mode == "rpm"
            else tr_df["posted_rate"].to_numpy()
        )
        model = make_model()
        model.fit(X_tr, y_tr)

        p_tr_raw = model.predict(X_tr)
        p_tr = p_tr_raw * tr_df["distance"].to_numpy() if target_mode == "rpm" else p_tr_raw
        train_rmse_list.append(
            regression_metrics(tr_df["posted_rate"].to_numpy(), p_tr)["rmse"]
        )

        p_va_raw = model.predict(X_va)
        p_va = p_va_raw * va_df["distance"].to_numpy() if target_mode == "rpm" else p_va_raw
        y_va = va_df["posted_rate"].to_numpy()

        fold_all.append(regression_metrics(y_va, p_va))
        fold_core.append(regression_metrics(y_va[va_core_sub], p_va[va_core_sub]))

    city_tr_mask, city_va_mask, _ = city_split
    tr_c = df[city_tr_mask & is_core] if train_core_only else df[city_tr_mask]
    va_c = df[city_va_mask]
    va_c_core = is_core[city_va_mask].to_numpy()

    prep_c = build_preprocessor(scale_numeric=scale_numeric, include_doy_raw=include_doy_raw)
    X_tr_c = prep_c.fit_transform(tr_c.drop(columns=["posted_rate"]))
    X_va_c = prep_c.transform(va_c.drop(columns=["posted_rate"]))
    y_tr_c = (
        (tr_c["posted_rate"] / tr_c["distance"]).to_numpy()
        if target_mode == "rpm"
        else tr_c["posted_rate"].to_numpy()
    )
    m_c = make_model()
    m_c.fit(X_tr_c, y_tr_c)
    p_c = m_c.predict(X_va_c) * (
        va_c["distance"].to_numpy() if target_mode == "rpm" else 1.0
    )
    city_all_m = regression_metrics(va_c["posted_rate"].to_numpy(), p_c)
    city_core_m = regression_metrics(
        va_c["posted_rate"].to_numpy()[va_c_core], p_c[va_c_core]
    )

    elapsed = time.perf_counter() - t0
    return {
        "model": name,
        "target_mode": target_mode,
        "train_core_only": train_core_only,
        "include_doy_raw": include_doy_raw,
        "cv_all_mae": float(np.mean([m["mae"] for m in fold_all])),
        "cv_all_rmse": float(np.mean([m["rmse"] for m in fold_all])),
        "cv_all_r2": float(np.mean([m["r2"] for m in fold_all])),
        "cv_core_mae": float(np.mean([m["mae"] for m in fold_core])),
        "cv_core_rmse": float(np.mean([m["rmse"] for m in fold_core])),
        "cv_core_mape_pct": float(np.mean([m["mape_pct"] for m in fold_core])),
        "cv_core_r2": float(np.mean([m["r2"] for m in fold_core])),
        "holdout_sep_oct_all_mae": fold_all[-1]["mae"],
        "holdout_sep_oct_all_rmse": fold_all[-1]["rmse"],
        "holdout_sep_oct_core_mae": fold_core[-1]["mae"],
        "holdout_sep_oct_core_rmse": fold_core[-1]["rmse"],
        "holdout_sep_oct_core_r2": fold_core[-1]["r2"],
        "unseen_city_all_mae": city_all_m["mae"],
        "unseen_city_core_mae": city_core_m["mae"],
        "unseen_city_core_rmse": city_core_m["rmse"],
        "mean_train_rmse": float(np.mean(train_rmse_list)),
        "time_s": round(elapsed, 2),
    }


def main() -> None:
    df = pd.read_csv(ROOT / "train-test.csv")
    df["date"] = pd.to_datetime(df["date"])
    is_core = identify_core_rows(df, "posted_rate")
    folds = expanding_time_folds(df["date"])
    city_split = unseen_city_split(df, n_cities=8, seed=42)

    candidates = [
        ("Dummy_Median_Raw", lambda: DummyRegressor(strategy="median"), False, "raw", False, True),
        ("Ridge_Raw_Core", lambda: Ridge(alpha=10.0), True, "raw", True, True),
        ("Ridge_RPM_Core", lambda: Ridge(alpha=10.0), True, "rpm", True, True),
        (
            "RF_RPM_Core",
            lambda: RandomForestRegressor(
                n_estimators=120, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=42
            ),
            False,
            "rpm",
            True,
            True,
        ),
        (
            "ExtraTrees_RPM_Core",
            lambda: ExtraTreesRegressor(
                n_estimators=120, max_depth=18, min_samples_leaf=5, n_jobs=-1, random_state=42
            ),
            False,
            "rpm",
            True,
            True,
        ),
        (
            "HGB_L2_Raw_Full",
            lambda: HistGradientBoostingRegressor(max_iter=300, random_state=42),
            False,
            "raw",
            False,
            True,
        ),
        (
            "HGB_L2_RPM_Core",
            lambda: HistGradientBoostingRegressor(max_iter=300, random_state=42),
            False,
            "rpm",
            True,
            True,
        ),
        (
            "HGB_L1_RPM_Full",
            lambda: HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=300, random_state=42
            ),
            False,
            "rpm",
            False,
            True,
        ),
        (
            "LGBM_L2_RPM_Core",
            lambda: LGBMRegressor(
                n_estimators=400,
                learning_rate=0.05,
                num_leaves=63,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            ),
            False,
            "rpm",
            True,
            True,
        ),
        (
            "LGBM_Huber_RPM_Full",
            lambda: LGBMRegressor(
                objective="huber",
                alpha=0.15,
                n_estimators=400,
                learning_rate=0.05,
                num_leaves=63,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            ),
            False,
            "rpm",
            False,
            True,
        ),
        (
            "LGBM_L2_RPM_Core_NoDoyRaw",
            lambda: LGBMRegressor(
                n_estimators=400,
                learning_rate=0.05,
                num_leaves=63,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            ),
            False,
            "rpm",
            True,
            False,
        ),
    ]

    rows = []
    for cand in candidates:
        res = evaluate_candidate(df, is_core, folds, city_split, *cand)
        rows.append(res)
        print(
            f"{res['model']:26s} | CV_All MAE={res['cv_all_mae']:6.2f} RMSE={res['cv_all_rmse']:6.2f} "
            f"| CV_Core MAE={res['cv_core_mae']:5.2f} RMSE={res['cv_core_rmse']:6.2f} R2={res['cv_core_r2']:.5f} "
            f"| SepOct_Core MAE={res['holdout_sep_oct_core_mae']:5.2f} "
            f"| City_Core MAE={res['unseen_city_core_mae']:5.2f} | {res['time_s']:.1f}s"
        )

    out_path = ROOT / "reports" / "model_comparison.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\nSaved comparison table to {out_path}")


if __name__ == "__main__":
    main()
