"""Train and evaluate the final freight rate model and persist artifacts under models/."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("reports/.mplconfig").resolve()))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from src.evaluation import expanding_time_folds, regression_metrics, unseen_city_split
from src.preprocessing import build_preprocessor, identify_core_rows

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MODEL_PARAMS = {
    "loss": "absolute_error",
    "max_iter": 300,
    "random_state": 42,
}


def fit_and_predict_rpm(
    train_df: pd.DataFrame, eval_df: pd.DataFrame
) -> tuple[object, object, np.ndarray]:
    """Fit preprocessor and RPM regressor on train_df only and predict total rate on eval_df."""
    prep = build_preprocessor(scale_numeric=False, include_doy_raw=True)
    X_tr = prep.fit_transform(train_df.drop(columns=["posted_rate"]))
    y_tr_rpm = (train_df["posted_rate"] / train_df["distance"]).to_numpy()

    model = HistGradientBoostingRegressor(**MODEL_PARAMS)
    model.fit(X_tr, y_tr_rpm)

    X_ev = prep.transform(eval_df.drop(columns=["posted_rate"], errors="ignore"))
    pred_rate = model.predict(X_ev) * eval_df["distance"].to_numpy()
    return prep, model, pred_rate


def save_diagnostics_plot(
    holdout_df: pd.DataFrame,
    holdout_pred: np.ndarray,
    is_core_holdout: np.ndarray,
    imp_df: pd.DataFrame,
) -> None:
    """Save holdout parity, residual, and permutation importance diagnostics."""
    y_true = holdout_df["posted_rate"].to_numpy()
    residuals = y_true - holdout_pred

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)

    # 1. Actual vs Predicted (Core vs Outliers on Sep-Oct Holdout)
    axes[0].scatter(
        y_true[is_core_holdout],
        holdout_pred[is_core_holdout],
        s=7,
        alpha=0.3,
        color="#064A56",
        label=f"Core (n={is_core_holdout.sum():,})",
    )
    axes[0].scatter(
        y_true[~is_core_holdout],
        holdout_pred[~is_core_holdout],
        s=14,
        alpha=0.75,
        color="#D1495B",
        label=f"Extreme outliers (n={(~is_core_holdout).sum():,})",
    )
    max_lim = max(y_true[is_core_holdout].max(), holdout_pred[is_core_holdout].max()) * 1.05
    axes[0].plot([0, max_lim], [0, max_lim], linestyle="--", color="#222222", linewidth=1.2)
    axes[0].set_xlim(0, max_lim)
    axes[0].set_ylim(0, max_lim)
    axes[0].set_title("Sep–Oct Holdout: Predicted vs. Actual", fontweight="bold")
    axes[0].set_xlabel("Actual Posted Rate ($)")
    axes[0].set_ylabel("Predicted Rate ($)")
    axes[0].legend(frameon=False, markerscale=1.6)
    axes[0].grid(alpha=0.25)

    # 2. Core residual distribution
    core_res = residuals[is_core_holdout]
    axes[1].hist(core_res, bins=60, color="#1F7A8C", alpha=0.88, edgecolor="white")
    axes[1].axvline(0, color="#222222", linestyle="--", linewidth=1.2)
    axes[1].set_title("Sep–Oct Core Residuals (Actual - Pred)", fontweight="bold")
    axes[1].set_xlabel("Residual ($)")
    axes[1].set_ylabel("Load Count")
    axes[1].grid(axis="y", alpha=0.25)

    # 3. Top 12 Permutation Importances (Sep-Oct Holdout, Core)
    top_imp = imp_df.head(12).iloc[::-1]
    axes[2].barh(top_imp["feature"], top_imp["importance_mean"], color="#064A56", alpha=0.9)
    axes[2].set_title("Top 12 Feature Importances (Holdout)", fontweight="bold")
    axes[2].set_xlabel("Permutation Importance (RPM R^2 drop)")
    axes[2].grid(axis="x", alpha=0.25)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_diagnostics.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ROOT / "train-test.csv")
    df["date"] = pd.to_datetime(df["date"])
    is_core = identify_core_rows(df, "posted_rate")

    # 1. Expanding-window chronological CV
    cv_details = []
    for fold_name, tr_mask, va_mask in expanding_time_folds(df["date"]):
        tr_df = df[tr_mask]
        va_df = df[va_mask]
        va_core = is_core[va_mask].to_numpy()

        prep, model, pred_va = fit_and_predict_rpm(tr_df, va_df)
        y_va = va_df["posted_rate"].to_numpy()
        m_all = regression_metrics(y_va, pred_va)
        m_core = regression_metrics(y_va[va_core], pred_va[va_core])
        cv_details.append(
            {
                "fold": fold_name,
                "n_train": int(len(tr_df)),
                "n_val": int(len(va_df)),
                "all": m_all,
                "core": m_core,
            }
        )

    # 2. Final Chronological Holdout (Jan-Aug -> Sep-Oct)
    tr_hold = df[df["date"] < "2025-09-01"]
    va_hold = df[df["date"] >= "2025-09-01"]
    va_hold_core = is_core[df["date"] >= "2025-09-01"].to_numpy()

    prep_hold, model_hold, pred_hold = fit_and_predict_rpm(tr_hold, va_hold)
    holdout_all = regression_metrics(va_hold["posted_rate"].to_numpy(), pred_hold)
    holdout_core = regression_metrics(
        va_hold["posted_rate"].to_numpy()[va_hold_core], pred_hold[va_hold_core]
    )

    # Permutation importance on clean Sep-Oct holdout
    X_hold_core = prep_hold.transform(
        va_hold.loc[va_hold_core].drop(columns=["posted_rate"])
    )
    y_hold_core_rpm = (
        va_hold.loc[va_hold_core, "posted_rate"] / va_hold.loc[va_hold_core, "distance"]
    ).to_numpy()
    perm = permutation_importance(
        model_hold,
        X_hold_core,
        y_hold_core_rpm,
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    feat_names = [
        n.replace("num__", "").replace("cat__", "")
        for n in prep_hold.named_steps["columns"].get_feature_names_out()
    ]
    imp_df = (
        pd.DataFrame(
            {
                "feature": feat_names,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.to_csv(REPORTS_DIR / "feature_importances.csv", index=False)
    save_diagnostics_plot(va_hold, pred_hold, va_hold_core, imp_df)

    # 3. Unseen-8-City Stress Validation
    c_tr_mask, c_va_mask, held_cities = unseen_city_split(df, n_cities=8, seed=42)
    _, _, pred_city = fit_and_predict_rpm(df[c_tr_mask], df[c_va_mask])
    c_va_core = is_core[c_va_mask].to_numpy()
    city_all = regression_metrics(df.loc[c_va_mask, "posted_rate"].to_numpy(), pred_city)
    city_core = regression_metrics(
        df.loc[c_va_mask, "posted_rate"].to_numpy()[c_va_core], pred_city[c_va_core]
    )

    # 4. Retrain final model on ALL 48,000 rows of train-test.csv
    final_prep, final_model, pred_train = fit_and_predict_rpm(df, df)
    train_all = regression_metrics(df["posted_rate"].to_numpy(), pred_train)
    train_core = regression_metrics(
        df.loc[is_core, "posted_rate"].to_numpy(), pred_train[is_core.to_numpy()]
    )

    artifact = {
        "preprocessor": final_prep,
        "model": final_model,
        "target_mode": "rpm",
        "model_params": MODEL_PARAMS,
        "feature_names": feat_names,
        "train_rows": int(len(df)),
    }
    model_path = MODELS_DIR / "freight_rate_model.joblib"
    joblib.dump(artifact, model_path)

    summary = {
        "model_class": "HistGradientBoostingRegressor",
        "target_mode": "rate_per_mile (multiplied by distance at inference)",
        "model_params": MODEL_PARAMS,
        "expanding_cv_folds": cv_details,
        "expanding_cv_mean_all": {
            k: float(np.mean([f["all"][k] for f in cv_details]))
            for k in ["mae", "rmse", "mape_pct", "r2"]
        },
        "expanding_cv_mean_core": {
            k: float(np.mean([f["core"][k] for f in cv_details]))
            for k in ["mae", "rmse", "mape_pct", "r2"]
        },
        "holdout_sep_oct_all": holdout_all,
        "holdout_sep_oct_core": holdout_core,
        "unseen_8_city_stress": {
            "held_cities": held_cities,
            "all": city_all,
            "core": city_core,
        },
        "final_full_train_fit_in_sample": {
            "all": train_all,
            "core": train_core,
        },
    }
    with open(REPORTS_DIR / "final_model_metrics.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("Saved final model artifact:", model_path)
    print(
        f"Holdout Sep-Oct | All: MAE={holdout_all['mae']:.2f}, RMSE={holdout_all['rmse']:.2f} "
        f"| Core: MAE={holdout_core['mae']:.2f}, RMSE={holdout_core['rmse']:.2f}, R2={holdout_core['r2']:.5f}"
    )
    print(
        f"Unseen 8-City   | All: MAE={city_all['mae']:.2f}, RMSE={city_all['rmse']:.2f} "
        f"| Core: MAE={city_core['mae']:.2f}, RMSE={city_core['rmse']:.2f}, R2={city_core['r2']:.5f}"
    )


if __name__ == "__main__":
    main()
