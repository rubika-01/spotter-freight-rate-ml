# Spotter Freight Rate Prediction — ML Engineering Solution

End-to-end, reproducible tabular regression pipeline predicting freight `posted_rate` ($) across 12,000 validation loads (`2025-11-01` to `2025-12-31`) and the 31-day fixed-lane December benchmark (`Lexington` to `Fort Wayne`, `360` miles, `Dry Van`, `32,000 lb`).

---

## Repository Structure

```text
src/
  data_analysis.py       # EDA & data-quality plots saved to reports/figures/
  preprocessing.py       # Leak-free scikit-learn FeatureEngineer + ColumnTransformer
  evaluation.py          # Metrics (MAE, RMSE, MAPE, R^2), expanding CV & unseen-city splits
  compare_models.py      # Baseline & candidate model benchmark
  tune.py                # Randomized hyperparameter search across expanding chronological CV
  train.py               # Chronological/unseen-city evaluation + full-data final model persistence
  predict.py             # Generates validation_predictions.csv & december_predictions.csv
  validate_submission.py # Independent schema, ID-alignment, and numeric sanity checks
  build_report.py        # Builds reports/assessment_report.pdf from verified outputs
models/
  freight_rate_model.joblib
reports/
  assessment_report.pdf
  initial_data_inspection.md
  eda_report.md
  validation_strategy.md
  loom_script.md
  final_model_metrics.json
  model_comparison.csv
  tuning_results.csv
  feature_importances.csv
  figures/
    target_distribution.png
    quote_signal_regime_shift.png
    temporal_market_dynamics.png
    freight_drivers_and_anomalies.png
    model_diagnostics.png
    candidate_december.png
scorer_results/
  candidate_december.png
score.py                 # Official scoring & December chart script (reconstructed verbatim from supplied PDF code.py)
requirements.txt
validation_predictions.csv
december_predictions.csv
FINAL_ASSESSMENT_CHECKLIST.md
```

---

## Environment Setup & Dependencies

Python `3.10+` is required. Install dependencies via:

```bash
python -m pip install -r requirements.txt
```

Core scorer requirements (`matplotlib>=3.8,<4`, `numpy>=1.26,<3`, `pandas>=2.0,<3`) plus modeling dependencies (`scikit-learn>=1.5,<2`, `lightgbm>=4.0,<5`, `joblib>=1.3,<2`) are pinned in `requirements.txt`.

---

## Data File Requirements

Place the supplied assessment files in the project root (ignored by `.gitignore` so confidential assessment data is not committed to GitHub):

- `train-test.csv` (`48,000` rows, `2025-01-01` to `2025-10-31`)
- `validation.csv` (`12,000` rows, `2025-11-01` to `2025-12-31`)
- `validation-predictions-template.csv` (`12,000` rows, `load_id,predicted_rate`)
- `december-chart-inputs.csv` (`31` rows, `2025-12-01` to `2025-12-31`)

---

## Reproducible Run Instructions

### 1. Exploratory Data Analysis
```bash
python -m src.data_analysis
```

### 2. Model Comparison & Hyperparameter Tuning
```bash
python -m src.compare_models
python -m src.tune
```

### 3. Validation & Final Model Training
Evaluates the selected model on the 3 expanding-window chronological folds, the Sep–Oct 2025 holdout, and the unseen-8-city stress split, then retrains on all `48,000` labeled rows of `train-test.csv` and saves `models/freight_rate_model.joblib`:
```bash
python -m src.train
```

### 4. Prediction Generation & Submission Verification
Generates `validation_predictions.csv` (`12,000` rows) and `december_predictions.csv` (`31` rows), then independently validates schema, row count, ID alignment, finiteness, and positivity:
```bash
python -m src.predict
python -m src.validate_submission
```

### 5. Official Scoring & December Chart Generation
> Note: The workspace supplied `code.py` as a 3-page PDF printout of `score.py`. `score.py` in this repository is reconstructed verbatim from that PDF without modifying any validation or plotting logic.
```bash
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv --output-dir scorer_results
```

### 6. PDF Assessment Report Generation
```bash
python -m src.build_report
```

---

## Validation Strategy & Model Rationale

- **Validation Strategy:** Because `validation.csv` is a strict 61-day future forecast window (`2025-11-01` to `2025-12-31`) with **8 unseen cities** and a **decoupled `quote_signal`**, random splitting leaks temporal and spatial state. We validate with:
  1. **3-Fold Expanding-Window Chronological CV:** Jan–Apr → May–Jun, Jan–Jun → Jul–Aug (covering decoupled August), and Jan–Aug → Sep–Oct (2-month chronological holdout matching the Nov–Dec horizon).
  2. **Unseen-8-City Stress Split (`seed=42`):** Holds out 8 cities completely from training (`35,438` training rows; `12,562` total evaluation rows, `12,403` Core) to verify coordinate-based spatial generalization.
- **Data-Quality Remediation:**
  - Dropped `quote_signal` after proving sign inversions in Apr/May/Jul/Oct and complete noise decoupling in Aug and Nov–Dec (`validation.csv`).
  - Corrected `292` negative-signed `weight` records in training (`145` in validation) via `abs(weight)` + `weight_was_negative` indicator.
  - Imputed missing `weight` (`0.625%` train / `1.375%` val) and `market_index` (`0.779%` train / `2.075%` val) strictly within training folds, plus missingness indicators.
  - Fitted city `(lat, lon)` median lookups on training data so `december-chart-inputs.csv` receives consistent coordinates automatically.
- **Model Rationale:** Predicting `rate_per_mile = posted_rate / distance` with `HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, random_state=42)` (then multiplying predicted RPM by `distance`) stabilizes variance across 70–3,440 mile hauls and resists the `1.41%` extreme target spikes without dropping training rows. It outperformed Ridge, Random Forest, Extra Trees, and 22 tuned HGB/LightGBM candidates, achieving **$59.79 Core MAE ($85.87 RMSE, R² = 0.99610)** on the Sep–Oct holdout and **$37.04 Core MAE (R² = 0.99851)** on unseen cities.

---

## Output File Description

- `validation_predictions.csv`: Exact `load_id,predicted_rate` schema (`12,000` rows matching `validation-predictions-template.csv` order; range `$191.75` to `$6,816.70`, median `$2,034.41`).
- `scorer_results/candidate_december.png` & `reports/figures/candidate_december.png`: Official fixed-lane December 2025 chart generated by `score.py`.
- `reports/assessment_report.pdf`: Complete 8-page technical report.

---

## Reproducibility

All random operations are pinned (`random_state=42` / `seed=42`). All preprocessing transformers fit strictly on training partitions, and `validation_predictions.csv` requires zero manual post-processing.
