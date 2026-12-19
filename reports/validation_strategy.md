# Validation Strategy

## 1. Dataset Structure & Leakage Risks

Inspection of `train-test.csv` (`48,000` rows, `2025-01-01` to `2025-10-31`) and `validation.csv` (`12,000` rows, `2025-11-01` to `2025-12-31`) identified three structural risks that invalidate naive random k-fold or random train-test splitting:

1. **Strict Temporal Ordering:** `validation.csv` is a 61-day future forecast window immediately following `train-test.csv`. Random splitting mixes same-day `market_index` levels and temporal trends across train and validation, artificially inflating validation metrics.
2. **Regime Shift in `quote_signal`:** In `train-test.csv`, `quote_signal` correlates `+0.996` with clean rate-per-mile in Jan–Mar/Jun/Sep, flips sign (`-0.993` to `-0.994`) in Apr–May/Jul/Oct, and decouples into uncorrelated noise in August (`r = -0.0136`) and in `validation.csv` Nov–Dec (`corr(quote_signal, distance) = +0.0114`). A random split or a single holdout on September/October alone would reward models that exploit `quote_signal`, causing catastrophic failure on `validation.csv`.
3. **Unseen Cities & Routes:** `validation.csv` introduces **8 cities** (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`) and **736 routes** absent from `train-test.csv`. Random row-level splitting allows city/route memorization.

---

## 2. Chosen Validation Methodology

We use a **two-part validation design**:

### A. Primary Validation: Chronological Expanding-Window CV + 2-Month Chronological Holdout
- **Final Chronological Holdout:**
  - **Train:** `2025-01-01` to `2025-08-31` (`38,477` total rows; `37,944` core non-outlier rows).
  - **Validation Holdout:** `2025-09-01` to `2025-10-31` (`9,523` total rows, ~19.8% of `train-test.csv`; `9,379` core non-outlier rows).
  - **Rationale:** Matches the exact 2-month (61-day) forward prediction horizon of `validation.csv` (`2025-11-01` to `2025-12-31`).
- **Expanding-Window Time-Series CV (3 rolling 2-month blocks):**
  - **Fold 1:** Train Jan–Apr (`19,110` rows) → Validate May–Jun (`9,696` rows)
  - **Fold 2:** Train Jan–Jun (`28,806` rows) → Validate Jul–Aug (`9,671` rows, covering the `quote_signal`-decoupled August regime)
  - **Fold 3:** Train Jan–Aug (`38,477` rows) → Validate Sep–Oct (`9,523` rows)
  - **Rationale:** Evaluates generalization across spring surge (`market_index ~ 1.30`), summer normalization (`0.98`), and fall easing (`0.89–0.96`).

### B. Secondary Stress Validation: Unseen-City Holdout (`seed=42`)
- Randomly hold out 8 cities (matching the 8 unseen cities in `validation.csv`) using a fixed seed (`np.random.default_rng(42)`), training on loads where **neither** `pickup` nor `delivery` is in the held-out set (`35,438` training rows) and validating on loads touching any held-out city (`12,562` total validation rows; `12,403` core non-outlier rows).
- **Rationale:** Confirms that engineered spatial coordinate features generalize to new cities without city-ID memorization.

---

## 3. Outlier & Leakage Rules

- **No target leakage:** All preprocessing (`CityCoordinateImputer`, `SimpleImputer`, `OneHotEncoder`, `StandardScaler`) is fitted strictly on the training split of each fold.
- **No validation filtering:** While we test whether excluding extreme target outliers (`ratio < 0.55` or `ratio > 1.80`, ~1.41% of rows) *during training* or using robust losses improves generalization, **validation metrics are always reported on the full unfiltered holdout AND separately on the core non-outlier holdout** for transparency.
- **No `quote_signal` usage:** Dropped cleanly in preprocessing due to verified decoupling in August and `validation.csv`.

---

## 4. Limitations

- `train-test.csv` covers only 10 months (Jan–Oct 2025), so true November–December calendar effects (Thanksgiving and Christmas shipping windows) cannot be directly observed in historical targets.
- Spotter's official ground-truth labels for `validation.csv` are withheld (`score.py` only validates schema and generates `candidate_december.png`), so all local accuracy metrics come from `train-test.csv` chronological and unseen-city splits.
