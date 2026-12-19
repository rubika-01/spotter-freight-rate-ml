# Exploratory Data Analysis & Data Quality Report

All figures below were generated reproducibly by [data_analysis.py](file:///C:/Main%20works/projects/ena%20spotter%20project/src/data_analysis.py) and saved under [reports/figures/](file:///C:/Main%20works/projects/ena%20spotter%20project/reports/figures/).

---

## Finding 1: Strong Right Skew & 1.41% Extreme Target Outliers in `posted_rate`

1. **What was observed:** `posted_rate` spans `$57.22` to `$25,533.00` (median `$2,030.76`). While 98.59% of loads sit tightly around `$1.67–$3.18/mile` (1st–99th percentile of rate-per-mile), **677 rows (1.41%)** exhibit extreme rate-per-mile (RPM) anomalies: **337 low outliers** (`0.17x–0.47x` of expected equipment-distance RPM) and **340 high outliers** (`2.13x–5.23x` of expected RPM), separated by a clear bimodal gap from the core distribution.
2. **Actual evidence:** See [target_distribution.png](file:///C:/Main%20works/projects/ena%20spotter%20project/reports/figures/target_distribution.png). Outlier prevalence is uniform across months (`1.24%–1.65%`) and equipment (`Dry Van`: `1.35%`, `Flatbed`: `1.44%`, `Reefer`: `1.51%`). Including those 1.41% extreme rows inflates September–October holdout RMSE of a baseline gradient boosted model from `$83.68` (`R^2 = 0.99630` on clean rows) to `$635.59` (`R^2 = 0.82654` on all rows).
3. **Why it matters:** Training an MSE (`L2`) regression objective directly on uncleaned 3x–5x target spikes biases conditional mean predictions upward across normal loads. Moreover, modeling `rate_per_mile = posted_rate / distance` (and then multiplying predicted RPM by `distance`) stabilizes variance across hauls ranging from 70 to 3,439.8 miles.
4. **Influence on preprocessing / modeling:** We evaluate both raw-target and RPM-target formulations, compare robust losses (`L1` / `Huber`) and training-only outlier filtering (never filtering validation/holdout ground truth during evaluation) in Phase 4.

---

## Finding 2: Severe Regime Shift & Decoupling in `quote_signal`

1. **What was observed:** `quote_signal` exhibits three distinct regimes across 2025:
   - **Months 1, 2, 3, 6, 9:** Strong positive correlation with clean RPM (`r ≈ +0.996`) and negative correlation with distance (`r ≈ -0.70` to `-0.72`).
   - **Months 4, 5, 7, 10:** Exact sign inversion (`quote_signal ≈ 4.18 - rpm`), yielding `r = -0.993` to `-0.994` with clean RPM (`r = -0.43` to `-0.47` across all rows incl. outliers) and `r ≈ +0.71` to `+0.72` with distance.
   - **Month 8 (August) and Validation (`2025-11`, `2025-12`):** Complete decoupling—`corr(quote_signal, distance)` collapses to `+0.015` (Aug), `+0.017` (Nov), and `+0.005` (Dec), and `corr(quote_signal, rpm)` in August drops to `-0.0136` overall (`+0.17` clean). Meanwhile `quote_signal` hovers around `mean ≈ 2.05`, `std ≈ 0.22` across all equipment types.
2. **Actual evidence:** See [quote_signal_regime_shift.png](file:///C:/Main%20works/projects/ena%20spotter%20project/reports/figures/quote_signal_regime_shift.png). Additionally, `december-chart-inputs.csv` omits `quote_signal` completely.
3. **Why it matters:** A model trained on random splits or naive chronological splits ending in September/October will rely heavily on `quote_signal`—and then fail catastrophically on `validation.csv` (Nov–Dec), where `quote_signal` is uninformative noise.
4. **Influence on preprocessing / modeling:** **Drop `quote_signal` completely** from model features (or explicitly verify via August stress tests that excluding `quote_signal` maximizes generalization to decoupled regimes).

---

## Finding 3: Sign-Flipped `weight` Values & Missingness in `weight` and `market_index`

1. **What was observed:**
   - **Negative weights:** **292 rows (0.61%)** in `train-test.csv` and **145 rows (1.21%)** in `validation.csv` have negative weights between `-47,500` and `-5,000` lb, mirroring the valid positive range (`5,000` to `47,500` lb).
   - **Missing values:** `weight` is missing in `300` training rows (`0.625%`) and `165` validation rows (`1.375%`); `market_index` is missing in `374` training rows (`0.779%`) and `249` validation rows (`2.075%`).
2. **Actual evidence:** See [freight_drivers_and_anomalies.png](file:///C:/Main%20works/projects/ena%20spotter%20project/reports/figures/freight_drivers_and_anomalies.png) (bottom-left). On the negative-weight subset, `corr(weight, rpm) = -0.1594`, whereas `corr(abs(weight), rpm) = +0.1594`, matching the positive correlation (`+0.1876`) observed across all clean loads.
3. **Why it matters:** Leaving negative weights uncorrected causes tree splits and linear slopes to misprice heavy negative-signed loads. Missing values require leak-free imputation fitted only on training data (or date-aware imputation for macro `market_index` within the same date).
4. **Influence on preprocessing / modeling:** Apply `abs(weight)` deterministically in preprocessing, add a `weight_was_missing` / `market_index_was_missing` indicator if helpful, and fit median imputers (or training-fitted imputers) inside `sklearn` pipelines.

---

## Finding 4: Eight Unseen Cities & 736 Unseen Routes in Validation

1. **What was observed:** `train-test.csv` contains 64 unique pickup/delivery cities (`4,014` routes). `validation.csv` contains **72** unique cities (`4,214` routes), introducing **8 unseen cities** (`Allentown`, `Charlotte`, `Chicago`, `Jackson`, `Knoxville`, `Laredo`, `Norfolk`, `San Diego`) and **736 unseen routes**.
2. **Actual evidence:** See [freight_drivers_and_anomalies.png](file:///C:/Main%20works/projects/ena%20spotter%20project/reports/figures/freight_drivers_and_anomalies.png) (bottom-right). All cities in both datasets have 100% consistent `(lat, lon)` coordinates, and road `distance` has a consistent circuity ratio over great-circle `haversine` distance (median `1.1822` in both train and validation; minimum `distance = 70.0` miles).
3. **Why it matters:** Models relying solely on raw city IDs or unregularized route target encoding cannot generalize to the 8 unseen validation cities (~11% of cities, appearing in ~20%+ of validation loads).
4. **Influence on preprocessing / modeling:** Engineer continuous spatial features (`pickup_lat`, `pickup_lon`, `delivery_lat`, `delivery_lon`, `haversine_miles`, `circuity = distance / haversine_miles`, directional `delta_lat`, `delta_lon`, `bearing_sin`, `bearing_cos`, and regional distance/midpoint coordinates), and test generalization explicitly via **Group/City-Holdout CV** in addition to chronological validation.

---

## Finding 5: Primary Rate Drivers — Distance Taper, Equipment Type, Market Index, and Calendar Seasonality

1. **What was observed:**
   - **Distance:** Strongest linear driver (`corr(distance, posted_rate) = +0.9085`). Rate per mile exhibits a strong nonlinear **short-haul taper** (dropping from `~$2.60–$2.95/mi` under 250 miles to `~$1.78–$2.03/mi` above 3,000 miles).
   - **Equipment:** Clear hierarchical premium (`Dry Van` median `$2.044/mi` < `Flatbed` `$2.214/mi` < `Reefer` `$2.300/mi`).
   - **Market Index & Calendar:** Daily mean `market_index` correlates `+0.655` with daily mean RPM (`train-test.csv`), peaking in May–June (`~1.28–1.30`) and easing to `0.89–0.96` in Aug–Oct (`0.91–0.95` in Nov–Dec `validation.csv`). Midweek loads (Wed/Thu) average `~$0.03–$0.04/mi` higher than weekend loads.
2. **Actual evidence:** See [temporal_market_dynamics.png](file:///C:/Main%20works/projects/ena%20spotter%20project/reports/figures/temporal_market_dynamics.png) and [freight_drivers_and_anomalies.png](file:///C:/Main%20works/projects/ena%20spotter%20project/reports/figures/freight_drivers_and_anomalies.png) (top-left, top-right).
3. **Why it matters:** Capturing nonlinear distance taper (via `log(distance)`, `1/distance`, and tree splits), equipment interactions, spatial geography, `market_index`, and cyclical calendar features (`day_of_week`, `month`/`day_of_year`) drives nearly all explainable freight-rate variance without relying on the corrupted `quote_signal`.
4. **Influence on preprocessing / modeling:** Also informs our `december-chart-inputs.csv` strategy: because `december-chart-inputs.csv` omits `lat/lon` and `market_index`, we can map `Lexington` and `Fort Wayne` coordinates from the training city lookup and examine how to handle missing `market_index` cleanly without target or validation leakage.
