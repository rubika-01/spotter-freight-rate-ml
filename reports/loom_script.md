# Spotter ML Engineer Assessment — Loom Walkthrough Script (2–3 Minutes)

**Target pace:** ~145–155 words/minute (~380 words total ≈ 2 min 30 sec).

---

### [0:00 – 0:25] Intro & Problem Setup
"Hi, I’m Rubika N, and I’ll walk through my Spotter Freight Rate ML solution. Our objective was to predict `posted_rate` across 12,000 validation loads in November–December 2025 using 48,000 labeled development loads from January–October 2025, plus generate the 31-day fixed-lane December forecast for `score.py`."

### [0:25 – 1:10] EDA & Data-Quality Findings
*(Screen: show `reports/figures/quote_signal_regime_shift.png` and `reports/figures/freight_drivers_and_anomalies.png`)*

"EDA surfaced four critical findings that shaped the entire pipeline:
1. **First, `quote_signal` has a severe regime shift.** In January–March, June, and September it correlates `+0.996` with clean rate-per-mile; in April, May, July, and October it flips sign to `-0.993`; and in August—as well as across all of November–December validation—it decouples completely into noise (`r ≈ 0.01`). Dropping `quote_signal` prevented catastrophic overfitting.
2. **Second, `weight` has sign-flipped values**—292 training rows and 145 validation rows are negative down to `-47,500` lb, which we fixed deterministically with `abs(weight)` plus a sign indicator, alongside training-fitted median imputation for missing `weight` and `market_index`.
3. **Third, validation introduces 8 unseen cities and 736 unseen routes**, so we rely on continuous spatial geometry—coordinates, haversine distance, circuity ratio, midpoint, and bearing—rather than memorizing city IDs.
4. **Fourth, 1.41% of training targets are extreme rate spikes** (`0.17x` to `5.23x` expected rate-per-mile), which heavily distort MSE."

### [1:10 – 1:45] Validation Strategy & Model Selection
*(Screen: show `reports/model_comparison.csv` or Page 5 & 7 of `reports/assessment_report.pdf`)*

"Because validation is a strict 2-month future horizon with unseen cities, random splitting would leak future market state. Instead, I used a **3-fold expanding-window chronological CV** ending with a **Sep–Oct 2-month holdout**, plus an **unseen-8-city stress split**.

Predicting **rate-per-mile (`posted_rate / distance`)** instead of raw dollars cut `HistGradientBoostingRegressor` core RMSE by 45.8%. And switching to **`loss="absolute_error"`** naturally resisted the 1.41% extreme outliers without dropping training rows. Default `HistGradientBoostingRegressor` beat Ridge, Random Forest, Extra Trees, and 22 randomized LightGBM and HGB tuning runs—achieving **$59.79 Core MAE ($85.87 RMSE, R² = 0.9961)** on the Sep–Oct holdout and **$37.04 Core MAE** on unseen cities."

### [1:45 – 2:25] Code Walkthrough
*(Screen: briefly scroll through `src/preprocessing.py`, `src/train.py`, `src/predict.py`)*

"In `src/preprocessing.py`, `FreightFeatureEngineer` fits city coordinate lookups strictly on training data—which also populates coordinates for `december-chart-inputs.csv`—and builds distance-taper, spatial, and cyclical calendar features inside a scikit-learn `Pipeline`.

In `src/train.py`, we evaluate all chronological and unseen-city splits before retraining on all 48,000 rows and saving `models/freight_rate_model.joblib`. `src/predict.py` then scores `validation.csv` and `december-chart-inputs.csv`."

### [2:25 – 2:45] Submission Verification & Closing
*(Screen: show `validation_predictions.csv` check and `scorer_results/candidate_december.png`)*

"Finally, `src/validate_submission.py` verified all 12,000 rows, exact `load_id` alignment, and positive numeric outputs (`$191.75` to `$6,816.70`, median `$2,034.41`), and `score.py` validated both files and generated `candidate_december.png`. Thank you!"
