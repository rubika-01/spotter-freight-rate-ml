"""Independently verify submission schema, alignment, and numeric integrity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ROWS = 12_000


def validate_submission(
    submission_path: Path = ROOT / "validation_predictions.csv",
    template_path: Path = ROOT / "validation-predictions-template.csv",
) -> None:
    """Validate mandatory submission constraints and raise AssertionError on any violation."""
    assert submission_path.is_file(), f"Missing output file: {submission_path}"
    assert template_path.is_file(), f"Missing template file: {template_path}"

    sub = pd.read_csv(submission_path)
    tpl = pd.read_csv(template_path)

    assert list(sub.columns) == ["load_id", "predicted_rate"], (
        f"Invalid columns: {list(sub.columns)}"
    )
    assert len(sub) == EXPECTED_ROWS, f"Expected {EXPECTED_ROWS} rows, got {len(sub)}"
    assert sub["load_id"].isna().sum() == 0, "Missing load_id values found"
    assert sub["load_id"].nunique() == EXPECTED_ROWS, "Duplicate load_id values found"
    assert (sub["load_id"].to_numpy() == tpl["load_id"].to_numpy()).all(), (
        "load_id values or row order do not match template"
    )

    rates = pd.to_numeric(sub["predicted_rate"], errors="coerce")
    assert rates.isna().sum() == 0, "Missing or non-numeric predicted_rate values found"
    assert np.isfinite(rates.to_numpy()).all(), "Non-finite predicted_rate values found"
    assert (rates > 0).all(), "Non-positive predicted_rate values found"

    print(
        f"PASS: {submission_path.name} verified "
        f"(rows={len(sub):,}, cols={list(sub.columns)}, "
        f"min=${rates.min():.2f}, median=${rates.median():.2f}, max=${rates.max():.2f})"
    )


if __name__ == "__main__":
    validate_submission()
