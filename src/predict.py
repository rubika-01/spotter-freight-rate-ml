"""Generate validation_predictions.csv and December chart predictions using the trained model."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def predict_rates(artifact: dict, df: pd.DataFrame) -> np.ndarray:
    """Apply saved preprocessor and RPM regressor to produce positive dollar rate predictions."""
    X = artifact["preprocessor"].transform(df)
    pred = artifact["model"].predict(X)
    if artifact["target_mode"] == "rpm":
        pred = pred * df["distance"].to_numpy(dtype=float)
    return np.round(pred, 2)


def main() -> None:
    artifact = joblib.load(ROOT / "models" / "freight_rate_model.joblib")

    # 1. Validation predictions (12,000 loads)
    val_df = pd.read_csv(ROOT / "validation.csv")
    template_df = pd.read_csv(ROOT / "validation-predictions-template.csv")

    val_preds = pd.DataFrame(
        {
            "load_id": val_df["load_id"],
            "predicted_rate": predict_rates(artifact, val_df),
        }
    )

    merged = template_df[["load_id"]].merge(val_preds, on="load_id", how="left")
    out_val = ROOT / "validation_predictions.csv"
    merged.to_csv(out_val, index=False)

    # 2. Fixed-lane December predictions (31 days)
    dec_df = pd.read_csv(ROOT / "december-chart-inputs.csv")
    dec_out_df = dec_df.copy()
    dec_out_df["predicted_rate"] = predict_rates(artifact, dec_df)
    out_dec = ROOT / "december_predictions.csv"
    dec_out_df.to_csv(out_dec, index=False)

    print(
        f"Wrote {out_val} ({len(merged):,} rows, "
        f"min=${merged['predicted_rate'].min():.2f}, max=${merged['predicted_rate'].max():.2f}, "
        f"median=${merged['predicted_rate'].median():.2f})"
    )
    print(
        f"Wrote {out_dec} ({len(dec_out_df):,} rows, "
        f"min=${dec_out_df['predicted_rate'].min():.2f}, max=${dec_out_df['predicted_rate'].max():.2f})"
    )


if __name__ == "__main__":
    main()
