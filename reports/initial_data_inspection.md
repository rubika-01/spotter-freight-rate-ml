# Initial Data Inspection Report

## 1. Workspace File Inventory

Actual files discovered in the workspace root (`c:\Main works\projects\ena spotter project`):

| Actual File | Size (bytes) | Actual Format / Notes |
| --- | ---: | --- |
| `train-test.csv` | 5,962,834 | Labeled development dataset (48,000 rows, 14 columns) |
| `validation.csv` | 1,393,399 | Unlabeled evaluation dataset (12,000 rows, 13 columns) |
| `validation-predictions-template.csv` | 132,023 | Output template (`load_id,predicted_rate`, 12,000 rows) |
| `december-chart-inputs.csv` | 1,643 | Fixed-lane December 2025 inputs (31 rows, 7 columns) |
| `freight-rate-ml-assessment-1-.pdf` | 118,409 | Official Spotter ML Engineer assessment instructions |
| `readme.pdf` | 44,572 | PDF print of `readme.md` |
| `code.py` | 55,528 | **PDF print (`%PDF-1.4`)** of `score.py` (3 pages), not a raw `.py` file |
| `teamtailor-na-maroon...requirements.txt...pdf` | 39,833 | PDF print of `requirements.txt` (`matplotlib>=3.8,<4`, `numpy>=1.26,<3`, `pandas>=2.0,<3`) |

> **Schema / Path Discrepancy Note:** The assessment instructions and `readme.pdf` reference paths `data/train_test.csv`, `data/validation.csv`, `data/validation_predictions_template.csv`, `data/december_chart_inputs.csv`, `score.py`, `README.md`, and `requirements.txt`. In the workspace root, the CSVs use hyphens instead of underscores and reside in the root directory, and `score.py`, `README.md`, and `requirements.txt` were supplied as PDF prints.

---

## 2. Dataset Dimensions, Schemas, and Types

### `train-test.csv` (48,000 rows × 14 columns)
- **Identifier:** `load_id` (`object`, `TR-000001` to `TR-048000`, 48,000 unique, 0 nulls, 0 duplicates).
- **Target variable:** `posted_rate` (`float64`, 0 nulls).
- **Categorical / string features (3):**
  - `pickup` (`object`, 64 unique cities, 0 nulls)
  - `delivery` (`object`, 64 unique cities, 0 nulls)
  - `equipment` (`object`, 3 unique values: `Dry Van`: 27,202; `Reefer`: 12,045; `Flatbed`: 8,753; 0 nulls)
- **Temporal column (1):**
  - `date` (`object`, monotonically increasing from `2025-01-01` to `2025-10-31`, 304 unique dates, 0 nulls)
- **Numerical features (8):**
  - `pickup_lat` (`float64`, 0 nulls)
  - `pickup_lon` (`float64`, 0 nulls)
  - `delivery_lat` (`float64`, 0 nulls)
  - `delivery_lon` (`float64`, 0 nulls)
  - `distance` (`float64`, min `70.0`, median `953.3`, max `3439.8`, 0 nulls, 0 non-positive)
  - `weight` (`float64`, **300 nulls = 0.625%**, min `-47500.0`, median `31436.5`, max `47500.0`, **292 negative values**)
  - `market_index` (`float64`, **374 nulls = 0.779%**, min `0.67639`, median `1.0558`, max `1.46778`)
  - `quote_signal` (`float64`, 0 nulls, min `0.69228`, median `2.05575`, max `3.61035`)

### `validation.csv` (12,000 rows × 13 columns)
- Same columns as `train-test.csv` excluding `posted_rate`.
- `load_id`: `TE-000001` to `TE-012000` (12,000 unique, 0 nulls).
- `date`: monotonically increasing from `2025-11-01` to `2025-12-31` (61 unique dates, strictly after `train-test.csv`).
- `pickup` / `delivery`: **72 unique cities** each (**8 unseen cities** not in `train-test.csv`: `Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`), producing **736 unseen routes** out of 4,214 validation routes.
- `equipment`: `Dry Van`: 6,780; `Reefer`: 3,051; `Flatbed`: 2,169.
- Missing values: `weight` has **165 nulls (1.375%)**; `market_index` has **249 nulls (2.075%)**.
- Anomalies: `weight` has **145 negative values** (min `-47500.0`).

### `validation-predictions-template.csv` (12,000 rows × 2 columns)
- Columns: `load_id`, `predicted_rate` (all 12,000 `predicted_rate` values currently `NaN`).

### `december-chart-inputs.csv` (31 rows × 7 columns)
- Columns: `pickup`, `delivery`, `distance`, `equipment`, `weight`, `date`, `predicted_rate`.
- Covers every day from `2025-12-01` to `2025-12-31` (31 rows).
- Fixed inputs: `pickup = Lexington`, `delivery = Fort Wayne`, `distance = 360`, `equipment = Dry Van`, `weight = 32000`.
- **Important schema difference:** Does NOT contain `pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `market_index`, or `quote_signal`. (Both `Lexington` and `Fort Wayne` appear in `train-test.csv`.)

---

## 3. Target Distribution & Duplicates

- `posted_rate` (`train-test.csv`, n = 48,000):
  - Min: `57.22`
  - 0.1%: `200.31`
  - 1%: `327.17`
  - 5%: `599.74`
  - 25%: `1,251.56`
  - 50% (Median): `2,030.76`
  - 75%: `3,330.75`
  - 95%: `4,953.77`
  - 99%: `5,972.83`
  - 99.9%: `12,854.56`
  - Max: `25,533.00` (strong right tail / extreme high values to investigate in EDA).
- Exact duplicate rows: `0` in `train-test.csv` and `0` in `validation.csv`.
- Feature-only duplicates (excluding `load_id`): `0` in `train-test.csv`.

---

## 4. Scoring Script Behavior & Metric (`code.py` / `score.py`)

From the 3-page PDF contents of `code.py` (which prints `score.py`):
- **CLI interface:**
  `python score.py --predictions <path> --december-predictions <path> [--output-dir scorer_results]`
- **Validation checks performed by `score.py`:**
  1. `predictions`: exact columns `["load_id", "predicted_rate"]`, exactly 12,000 rows, exact ID set `TE-000001`..`TE-012000`, finite numeric `predicted_rate > 0`.
  2. `december`: exact columns `["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]`, 31 unique dates `2025-12-01`..`2025-12-31`, fixed values (`Lexington`, `Fort Wayne`, `360.0`, `Dry Van`, `32000.0`), finite numeric `predicted_rate > 0`.
- **Chart output:** Generates `<output-dir>/candidate_december.png` (`figsize=(10.8, 4.8)`, `dpi=180`), plotting `predicted_rate` across Dec 1–31, 2025.
- **Evaluation metric:** `score.py` explicitly prints: `"Final validation metrics are calculated by Spotter after submission."` Ground-truth rates for `validation.csv` are withheld; Spotter evaluates predictions externally. Consequently, during local model development we will evaluate standard regression metrics: **MAE**, **RMSE**, **MAPE**, and **$R^2$** (with RMSE and MAE as primary selection criteria).

---

## 5. Key Modeling Risks & Recommended Validation Strategy

1. **Temporal distribution shift (Jan–Oct → Nov–Dec):** `train-test.csv` spans Jan–Oct 2025 while `validation.csv` spans Nov–Dec 2025. A purely random split would leak future market/seasonal state (`market_index`, `date`, `quote_signal`) into training and overestimate generalization. **Recommended validation strategy:** Chronological holdout (e.g., Sept–Oct 2025 as holdout, Jan–Aug 2025 as train) supplemented by expanding-window / blocked time-series CV.
2. **Unseen cities & routes in validation:** 8 cities (`Norfolk`, `Charlotte`, `Chicago`, `Knoxville`, `Allentown`, `Laredo`, `Jackson`, `San Diego`) and 736 routes appear in `validation.csv` but not in `train-test.csv`. Models must generalize via continuous spatial coordinates (`pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `distance`, bearing/haversine) rather than memorizing city names alone, and we should also test **city/group-unseen stress validation** alongside chronological validation.
3. **Data-quality anomalies:** Negative `weight` values (down to `-47,500`), missing `weight` and `market_index`, and extreme high `posted_rate` outliers (up to `25,533.00`) must be investigated in EDA before deciding cleaning/clipping/target-transformation rules.
4. **Feature mismatch for `december-chart-inputs.csv`:** The 31-row December chart file lacks `lat/lon`, `market_index`, and `quote_signal`, whereas `validation.csv` includes them. EDA must examine how `quote_signal` and `market_index` relate to `posted_rate` and `date`, and determine a clean, leak-free strategy for predicting `december-chart-inputs.csv` (while preserving maximum accuracy on `validation.csv`).
