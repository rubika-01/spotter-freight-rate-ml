"""Build a clean, multi-page PDF report (reports/assessment_report.pdf) from verified artifacts."""

from __future__ import annotations

import json
import os
import textwrap
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("reports/.mplconfig").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

plt.rcParams["text.parse_math"] = False
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TEAL = "#064A56"
SLATE = "#1F2D33"
MUTED = "#4E646B"
BORDER = "#D0DFE3"
BG_LIGHT = "#F4F8F9"


class ReportBuilder:
    """Letter-page PDF layout helper using Matplotlib PdfPages."""

    def __init__(self, pdf_path: Path) -> None:
        self.pdf = PdfPages(pdf_path)
        self.page_num = 0
        self.fig = None
        self.ax = None
        self.y = 0.94

    def new_page(self, title: str | None = None, subtitle: str | None = None) -> None:
        if self.fig is not None:
            self._finish_page()
        self.page_num += 1
        self.fig = plt.figure(figsize=(8.5, 11.0), dpi=180)
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0])
        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(0, 1)
        self.ax.axis("off")

        if title is not None:
            banner = FancyBboxPatch(
                (0.055, 0.875),
                0.89,
                0.085,
                boxstyle="round,pad=0.008,rounding_size=0.01",
                facecolor=TEAL,
                edgecolor="none",
            )
            self.ax.add_patch(banner)
            self.ax.text(0.075, 0.928, title, color="white", fontsize=14.5, fontweight="bold", va="center")
            if subtitle:
                self.ax.text(0.075, 0.895, subtitle, color="#D7EAEF", fontsize=8.5, va="center")
            self.y = 0.855
        else:
            self.ax.text(
                0.055,
                0.965,
                "Spotter Freight Rate ML Assessment Report",
                color=MUTED,
                fontsize=8,
                fontweight="bold",
            )
            self.ax.plot([0.055, 0.945], [0.955, 0.955], color=BORDER, linewidth=0.8)
            self.y = 0.935

    def _finish_page(self) -> None:
        self.ax.plot([0.055, 0.945], [0.042, 0.042], color=BORDER, linewidth=0.7)
        self.ax.text(0.055, 0.025, "Spotter ML Engineer Assessment | Reproducible Pipeline Output", color=MUTED, fontsize=7.5)
        self.ax.text(0.945, 0.025, f"Page {self.page_num}", color=MUTED, fontsize=7.5, ha="right")
        self.pdf.savefig(self.fig)
        plt.close(self.fig)
        self.fig = None

    def ensure_space(self, needed: float) -> None:
        if self.y - needed < 0.065:
            self.new_page()

    def heading(self, text: str) -> None:
        self.ensure_space(0.055)
        self.y -= 0.010
        self.ax.text(0.055, self.y, text, color=TEAL, fontsize=11.2, fontweight="bold", va="top")
        self.y -= 0.021
        self.ax.plot([0.055, 0.945], [self.y, self.y], color="#CFE0E4", linewidth=1.0)
        self.y -= 0.013

    def paragraph(self, text: str, width: int = 104, fontsize: float = 8.7, indent: float = 0.055) -> None:
        lines = textwrap.wrap(text, width=width)
        line_h = fontsize * 0.00182
        self.ensure_space(len(lines) * line_h + 0.012)
        for line in lines:
            self.ax.text(indent, self.y, line, color=SLATE, fontsize=fontsize, va="top")
            self.y -= line_h
        self.y -= 0.008

    def bullet(self, lead: str, body: str, width: int = 99, fontsize: float = 8.5) -> None:
        wrapped = textwrap.wrap(f"{lead} {body}", width=width)
        line_h = fontsize * 0.00182
        self.ensure_space(len(wrapped) * line_h + 0.010)
        self.ax.text(0.062, self.y, "\u2022", color=TEAL, fontsize=fontsize + 1, fontweight="bold", va="top")
        for line in wrapped:
            self.ax.text(0.078, self.y, line, color=SLATE, fontsize=fontsize, va="top")
            self.y -= line_h
        self.y -= 0.005

    def kpi_row(self, items: list[tuple[str, str]]) -> None:
        self.ensure_space(0.08)
        n = len(items)
        gap = 0.015
        w = (0.89 - gap * (n - 1)) / n
        h = 0.065
        y0 = self.y - h
        for i, (label, val) in enumerate(items):
            x0 = 0.055 + i * (w + gap)
            box = FancyBboxPatch(
                (x0, y0), w, h, boxstyle="round,pad=0.004,rounding_size=0.006", facecolor=BG_LIGHT, edgecolor=BORDER, linewidth=0.9
            )
            self.ax.add_patch(box)
            self.ax.plot([x0, x0], [y0 + 0.004, y0 + h - 0.004], color=TEAL, linewidth=3.2)
            self.ax.text(x0 + 0.012, y0 + h - 0.014, label.upper(), color=MUTED, fontsize=6.6, fontweight="bold", va="top")
            self.ax.text(x0 + 0.012, y0 + 0.014, val, color=TEAL, fontsize=11.5, fontweight="bold", va="bottom")
        self.y = y0 - 0.015

    def table(self, headers: list[str], rows: list[list[str]], col_widths: list[float], fontsize: float = 7.2) -> None:
        row_h = 0.022
        total_h = (len(rows) + 1) * row_h + 0.015
        self.ensure_space(total_h)
        x_starts = [0.055]
        for w in col_widths[:-1]:
            x_starts.append(x_starts[-1] + w)

        y_top = self.y
        hdr_patch = plt.Rectangle((0.055, y_top - row_h), sum(col_widths), row_h, facecolor="#E7F0F2", edgecolor=BORDER, linewidth=0.7)
        self.ax.add_patch(hdr_patch)
        for x, h_txt in zip(x_starts, headers):
            self.ax.text(x + 0.004, y_top - row_h / 2, h_txt, color=TEAL, fontsize=fontsize, fontweight="bold", va="center")

        cur_y = y_top - row_h
        for idx, row in enumerate(rows):
            bg = "#FFFFFF" if idx % 2 == 0 else "#F9FCFD"
            r_patch = plt.Rectangle((0.055, cur_y - row_h), sum(col_widths), row_h, facecolor=bg, edgecolor=BORDER, linewidth=0.5)
            self.ax.add_patch(r_patch)
            for x, val in zip(x_starts, row):
                self.ax.text(x + 0.004, cur_y - row_h / 2, str(val), color=SLATE, fontsize=fontsize, va="center")
            cur_y -= row_h

        self.y = cur_y - 0.014

    def image(self, img_path: Path, caption: str, max_h: float = 0.30) -> None:
        img = mpimg.imread(img_path)
        ih, iw = img.shape[0], img.shape[1]
        page_ratio = 8.5 / 11.0
        max_w = 0.88
        h_for_max_w = max_w * (ih / iw) * page_ratio
        if h_for_max_w <= max_h:
            w, h = max_w, h_for_max_w
        else:
            h = max_h
            w = h / ((ih / iw) * page_ratio)

        self.ensure_space(h + 0.04)
        x0 = 0.5 - w / 2
        y0 = self.y - h
        img_ax = self.fig.add_axes([x0, y0, w, h])
        img_ax.imshow(img)
        img_ax.axis("off")
        self.y = y0 - 0.008
        self.ax.text(0.5, self.y, caption, color=MUTED, fontsize=7.6, ha="center", va="top", style="italic")
        self.y -= 0.022

    def close(self) -> None:
        if self.fig is not None:
            self._finish_page()
        self.pdf.close()


def main() -> None:
    with open(REPORTS_DIR / "final_model_metrics.json", encoding="utf-8") as fh:
        metrics = json.load(fh)
    comp_df = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    tune_df = pd.read_csv(REPORTS_DIR / "tuning_results.csv").head(5)

    cv_all = metrics["expanding_cv_mean_all"]
    cv_core = metrics["expanding_cv_mean_core"]
    ho_all = metrics["holdout_sep_oct_all"]
    ho_core = metrics["holdout_sep_oct_core"]
    city_all = metrics["unseen_8_city_stress"]["all"]
    city_core = metrics["unseen_8_city_stress"]["core"]
    in_all = metrics["final_full_train_fit_in_sample"]["all"]
    in_core = metrics["final_full_train_fit_in_sample"]["core"]

    pdf_path = REPORTS_DIR / "assessment_report.pdf"
    rb = ReportBuilder(pdf_path)

    # PAGE 1
    rb.new_page(
        title="1. Spotter Freight Rate Machine Learning Assessment",
        subtitle="End-to-End Regression Pipeline, Validation Strategy, Data-Quality Fixes & December Rate Forecast",
    )
    rb.kpi_row(
        [
            ("Sep-Oct Holdout Core MAE", f"${ho_core['mae']:.2f}"),
            ("Sep-Oct Holdout Core R2", f"{ho_core['r2']:.5f}"),
            ("Unseen 8-City Core MAE", f"${city_core['mae']:.2f}"),
            ("Validation Predictions", "12,000 loads"),
        ]
    )
    rb.heading("2. Executive Summary")
    rb.paragraph(
        "This report documents a reproducible, leakage-free tabular regression workflow predicting freight posted_rate ($) "
        "across 12,000 validation loads (Nov-Dec 2025) and 31 daily fixed-lane December loads (Lexington to Fort Wayne, "
        "360 miles, Dry Van, 32,000 lb). Exploratory analysis uncovered three critical structural risks: (1) strict temporal "
        "separation between development (Jan-Oct 2025) and validation (Nov-Dec 2025), (2) a severe regime shift in quote_signal "
        "(inverting signs in Apr/May/Jul/Oct and decoupling completely into uncorrelated noise in Aug and Nov-Dec), and "
        "(3) 8 unseen cities and 736 unseen routes in validation. Modeling rate_per_mile = posted_rate / distance with "
        "HistGradientBoostingRegressor(loss='absolute_error', max_iter=300, random_state=42) achieves $59.79 Core MAE "
        "($85.87 RMSE, R2=0.99610) on the Sep-Oct chronological holdout and $37.04 Core MAE (R2=0.99851) on unseen cities."
    )
    rb.heading("3. Problem Definition")
    rb.paragraph(
        "Using train-test.csv (48,000 labeled loads, Jan-Oct 2025), the goal is to predict posted_rate ($) for 12,000 "
        "future loads in validation.csv (Nov-Dec 2025) and for 31 daily rows in december-chart-inputs.csv (Dec 1-31, 2025). "
        "Inspection of score.py (supplied as PDF print code.py) confirms that ground-truth validation rates are withheld and "
        "scored externally by Spotter; local evaluation therefore relies on MAE, RMSE, MAPE, and R2 across temporal and spatial splits."
    )
    rb.heading("4. Dataset Description")
    rb.table(
        ["Supplied File", "Rows", "Cols", "Date Span", "Key Schema & Coverage Notes"],
        [
            ["train-test.csv", "48,000", "14", "2025-01-01..10-31", "64 cities, 4,014 routes; target $57.22-$25,533.00 (med $2,030.76)"],
            ["validation.csv", "12,000", "13", "2025-11-01..12-31", "72 cities (8 unseen), 4,214 routes (736 unseen); no target"],
            ["validation-predictions-template.csv", "12,000", "2", "N/A", "Required schema: load_id,predicted_rate (TE-000001..TE-012000)"],
            ["december-chart-inputs.csv", "31", "7", "2025-12-01..12-31", "Lexington->Fort Wayne, 360mi, Dry Van, 32,000lb; no lat/lon/mi/qs"],
        ],
        [0.24, 0.07, 0.05, 0.16, 0.37],
    )
    rb.heading("5. Exploratory Data Analysis")
    rb.bullet(
        "Rate-per-Mile Normalization:",
        "Raw posted_rate correlates r=+0.9085 with distance (70.0-3,439.8 miles). Normalizing by distance yields a tight "
        "core RPM centered at $2.15/mi (1st-99th pct $1.67-$3.18/mi) with a clear short-haul taper (~$2.60-$2.95/mi under 250 mi "
        "tapering to ~$1.78-$2.03/mi above 3,000 mi).",
    )
    rb.bullet(
        "Equipment, Market & Calendar Drivers:",
        "Clean median RPM follows Dry Van ($2.044/mi) < Flatbed ($2.214/mi) < Reefer ($2.300/mi). Midweek loads (Wed/Thu) "
        "average ~$0.03-$0.04/mi above weekends. Daily mean market_index correlates r=+0.655 with daily mean RPM.",
    )
    rb.image(
        FIGURES_DIR / "target_distribution.png",
        "Figure 1: Raw posted_rate, log(1 + posted_rate), and core (98.59%) vs. extreme outlier (1.41%) rate-per-mile.",
        max_h=0.22,
    )

    # PAGE 2
    rb.new_page()
    rb.image(
        FIGURES_DIR / "temporal_market_dynamics.png",
        "Figure 2: Weekly clean rate-per-mile vs. market_index across 2025 (left) and day-of-week pricing effect (right).",
        max_h=0.22,
    )
    rb.heading("6. Data-Quality Findings & Remediation")
    rb.bullet(
        "quote_signal Regime Shift & Decoupling:",
        "Correlates +0.996 with clean RPM in Jan-Mar/Jun/Sep, flips to -0.993..-0.994 in Apr/May/Jul/Oct, and collapses to noise "
        "in Aug (r=-0.0136) and Nov-Dec validation (corr(quote_signal, distance)=+0.0114). Dropped completely from model inputs.",
    )
    rb.bullet(
        "Sign-Flipped Weights (0.61% Train / 1.21% Val):",
        "292 training rows (-47,500 to -5,000 lb) and 145 validation rows mirror valid positive weights. Raw corr(weight, RPM) "
        "is -0.1594 on negative rows vs +0.1594 after abs(weight), matching valid loads (+0.1876). Fixed via abs(weight) + indicator.",
    )
    rb.bullet(
        "Missing Values & Target Outliers:",
        "weight is missing in 0.625% train / 1.375% val; market_index in 0.779% train / 2.075% val (handled via training-fitted "
        "median imputation + missingness flags). 677 extreme target outliers (1.41%, 0.17x-0.47x or 2.13x-5.23x expected RPM) "
        "occur uniformly across months; using L1 loss (absolute_error) resists spikes while keeping all 48,000 training rows.",
    )
    rb.image(
        FIGURES_DIR / "quote_signal_regime_shift.png",
        "Figure 3: Monthly correlation of quote_signal with distance (blue) and RPM (red), proving sign flips and Nov-Dec decoupling.",
        max_h=0.22,
    )
    rb.image(
        FIGURES_DIR / "freight_drivers_and_anomalies.png",
        "Figure 4: Haul distance taper, sign-flipped weight anomaly, and 64 training vs. 8 unseen validation cities.",
        max_h=0.27,
    )

    # PAGE 3
    rb.new_page()
    rb.heading("7. Preprocessing & 8. Feature Engineering")
    rb.paragraph(
        "Implemented as a reusable scikit-learn Pipeline in src/preprocessing.py fitted strictly on each fold's training data:"
    )
    rb.bullet(
        "City Coordinate Lookup & Spatial Geometry:",
        "FreightFeatureEngineer learns median (lat, lon) per city from training data (imputing coordinates for schemas like "
        "december-chart-inputs.csv) and computes log_distance, inv_distance, haversine_miles, circuity_ratio (median 1.1822), "
        "delta_lat, delta_lon, abs_delta_lat, abs_delta_lon, manhattan_deg, mid_lat, mid_lon, bearing_sin, and bearing_cos.",
    )
    rb.bullet(
        "Load, Macro & Calendar Features:",
        "abs_weight, weight_per_mile, weight_is_missing, weight_was_negative, market_index, market_index_is_missing, "
        "one-hot equipment, day_of_week, is_weekend, day_of_month, is_month_end, day_of_year, and Fourier terms (doy/woy sin/cos).",
    )
    rb.heading("9. Train-Validation Split & 10. Leakage Prevention")
    rb.bullet(
        "Expanding-Window Chronological CV (3 Folds):",
        "Fold 1 (Jan-Apr -> May-Jun), Fold 2 (Jan-Jun -> Jul-Aug, testing the decoupled August regime), and Fold 3 "
        "(Jan-Aug -> Sep-Oct, 2-month chronological holdout matching the Nov-Dec validation horizon).",
    )
    rb.bullet(
        "Unseen-8-City Stress Validation (seed=42):",
        "Holds out 8 cities completely from training (Bakersfield, Hartford, Memphis, New York, San Antonio, Toledo, Tulsa, "
        "Washington) and evaluates on all 12,562 loads (12,403 Core) touching them to verify coordinate-based spatial generalization.",
    )
    rb.bullet(
        "Leakage Prevention:",
        "load_id and quote_signal are excluded; imputers, scalers, encoders, and city coordinates fit strictly on training "
        "splits; validation/holdout observations are never filtered (metrics reported on both all rows and core rows).",
    )
    rb.heading("11. Baseline Model & 12. Model Comparison")
    comp_rows = [
        [
            r["model"],
            r["target_mode"],
            f"${r['cv_all_mae']:.2f}",
            f"${r['cv_all_rmse']:.2f}",
            f"${r['cv_core_mae']:.2f}",
            f"${r['cv_core_rmse']:.2f}",
            f"{r['cv_core_r2']:.5f}",
            f"${r['holdout_sep_oct_core_mae']:.2f}",
            f"${r['unseen_city_core_mae']:.2f}",
        ]
        for _, r in comp_df.iterrows()
    ]
    rb.table(
        ["Model", "Target", "CV All MAE", "CV All RMSE", "CV Core MAE", "CV Core RMSE", "CV Core R2", "SepOct MAE", "City MAE"],
        comp_rows,
        [0.21, 0.06, 0.09, 0.09, 0.09, 0.095, 0.085, 0.09, 0.08],
        fontsize=6.8,
    )
    rb.ensure_space(0.22)
    rb.heading("Hyperparameter Tuning (Randomized Search, 22 Configs x 3 Folds)")
    tune_rows = [
        [
            r["model_family"],
            str(r["train_core_only"]),
            f"${r['cv_core_mae']:.2f}",
            f"${r['cv_core_rmse']:.2f}",
            f"${r['sep_oct_core_mae']:.2f}",
            r["params_json"][:64] + ("..." if len(r["params_json"]) > 64 else ""),
        ]
        for _, r in tune_df.iterrows()
    ]
    rb.table(
        ["Family", "CoreOnly", "CV Core MAE", "CV Core RMSE", "SepOct MAE", "Evaluated Parameters (Top 5)"],
        tune_rows,
        [0.07, 0.07, 0.09, 0.095, 0.09, 0.475],
        fontsize=6.8,
    )

    # PAGE 4
    rb.new_page()
    rb.heading("13. Final Model Selection Rationale")
    rb.paragraph(
        "Default HistGradientBoostingRegressor(loss='absolute_error', max_iter=300, random_state=42) predicting rate_per_mile "
        "on all training rows achieved the best overall CV score (CV Core MAE $73.14, RMSE $102.78, R2=0.99421; CV All MAE "
        "$126.74, RMSE $633.18), outperforming all 22 tuned HGB/LightGBM candidates (best tuned HGB RMSE $103.39; best tuned "
        "LightGBM $103.68), Random Forest ($109.66), Extra Trees ($116.60), and Ridge ($224.38). Per best practice, we retained "
        "the simpler default configuration. Predicting RPM rather than raw rates cut HGB Core RMSE by 45.8% ($189.70 -> $102.78)."
    )
    rb.heading("14. Evaluation Metrics (Distinguishing Validation, Stress, and In-Sample Splits)")
    eval_rows = [
        [
            f["fold"],
            f"{f['n_train']:,}/{f['n_val']:,}",
            f"${f['all']['mae']:.2f}",
            f"${f['all']['rmse']:.2f}",
            f"{f['all']['r2']:.5f}",
            f"${f['core']['mae']:.2f}",
            f"${f['core']['rmse']:.2f}",
            f"{f['core']['mape_pct']:.2f}%",
            f"{f['core']['r2']:.5f}",
        ]
        for f in metrics["expanding_cv_folds"]
    ]
    eval_rows.extend(
        [
            ["Expanding CV Mean", "-", f"${cv_all['mae']:.2f}", f"${cv_all['rmse']:.2f}", f"{cv_all['r2']:.5f}", f"${cv_core['mae']:.2f}", f"${cv_core['rmse']:.2f}", f"{cv_core['mape_pct']:.2f}%", f"{cv_core['r2']:.5f}"],
            ["Sep-Oct Holdout", "38,477/9,523", f"${ho_all['mae']:.2f}", f"${ho_all['rmse']:.2f}", f"{ho_all['r2']:.5f}", f"${ho_core['mae']:.2f}", f"${ho_core['rmse']:.2f}", f"{ho_core['mape_pct']:.2f}%", f"{ho_core['r2']:.5f}"],
            ["Unseen 8-City Stress", "35,438/12,562", f"${city_all['mae']:.2f}", f"${city_all['rmse']:.2f}", f"{city_all['r2']:.5f}", f"${city_core['mae']:.2f}", f"${city_core['rmse']:.2f}", f"{city_core['mape_pct']:.2f}%", f"{city_core['r2']:.5f}"],
            ["Full Train (In-Sample)", "48,000/48,000", f"${in_all['mae']:.2f}", f"${in_all['rmse']:.2f}", f"{in_all['r2']:.5f}", f"${in_core['mae']:.2f}", f"${in_core['rmse']:.2f}", f"{in_core['mape_pct']:.2f}%", f"{in_core['r2']:.5f}"],
        ]
    )
    rb.table(
        ["Evaluation Split", "Train/Val", "All MAE", "All RMSE", "All R2", "Core MAE", "Core RMSE", "Core MAPE", "Core R2"],
        eval_rows,
        [0.17, 0.11, 0.08, 0.085, 0.08, 0.085, 0.09, 0.09, 0.09],
        fontsize=6.8,
    )
    rb.paragraph(
        "Note: Expanding CV, Sep-Oct Holdout, and Unseen 8-City metrics are out-of-sample on train-test.csv; Full Train metrics "
        "are in-sample only. Official ground-truth evaluation metrics on validation.csv are computed by Spotter after submission."
    )
    rb.image(
        FIGURES_DIR / "model_diagnostics.png",
        "Figure 5: Sep-Oct Holdout predicted vs. actual parity, core residual histogram, and top 12 permutation importances.",
        max_h=0.22,
    )
    rb.heading("15. Final Training & 16. Prediction Generation Methodology")
    rb.paragraph(
        "After freezing validation results, src/train.py retrained the preprocessing + HistGradientBoostingRegressor pipeline on "
        "all 48,000 rows of train-test.csv and saved it to models/freight_rate_model.joblib. src/predict.py scored all 12,000 "
        "loads in validation.csv aligned to validation-predictions-template.csv (validation_predictions.csv: min $191.75, "
        "median $2,034.41, max $6,816.70) and all 31 rows of december-chart-inputs.csv (december_predictions.csv: min $828.34, "
        "max $833.15). src/validate_submission.py independently verified row counts, column order, ID uniqueness, finiteness, and positivity."
    )

    # PAGE 5
    rb.new_page()
    rb.heading("17. Fixed December Prediction Chart (Generated by score.py)")
    rb.paragraph(
        "Workspace file code.py was supplied as a 3-page PDF printout of score.py. We reconstructed score.py verbatim without "
        "modifying any validation or plotting logic and executed: python score.py --predictions validation_predictions.csv "
        "--december-predictions december_predictions.csv --output-dir reports/figures (and scorer_results). The official scorer "
        "validated all 12,000 final predictions and 31 December predictions and generated candidate_december.png below."
    )
    rb.image(
        FIGURES_DIR / "candidate_december.png",
        "Figure 6: Official candidate_december.png produced by score.py (Lexington to Fort Wayne, 360 mi, Dry Van, 32,000 lb).",
        max_h=0.31,
    )
    rb.heading("18. Limitations")
    rb.bullet(
        "No Historical Nov-Dec Labels:",
        "train-test.csv ends October 31, 2025, so true late-Q4 holiday surge patterns are not directly observed in historical "
        "targets; Nov-Dec forecasts rely on observed market_index levels in validation.csv, equipment/spatial structure, and calendar cycles.",
    )
    rb.bullet(
        "Omitted Features in december-chart-inputs.csv:",
        "Because december-chart-inputs.csv omits market_index and coordinates, coordinates are filled from the training city "
        "lookup (Lexington, Fort Wayne) and market_index uses training-median imputation (~1.0558) without peeking at validation.csv.",
    )
    rb.bullet(
        "Unpredictable Rate Spikes (1.41%):",
        "Extreme target anomalies (0.17x-5.23x normal RPM) cannot be predicted from load features; L1 loss prioritizes accuracy "
        "on the 98.59% core freight market.",
    )
    rb.heading("19. Reproducibility")
    rb.paragraph(
        "All preprocessing, validation, tuning, training, prediction, and verification steps are deterministic (random_state=42) "
        "and reproducible via: python -m src.data_analysis; python -m src.compare_models; python -m src.tune; "
        "python -m src.train; python -m src.predict; python -m src.validate_submission; python score.py --predictions "
        "validation_predictions.csv --december-predictions december_predictions.csv --output-dir scorer_results."
    )
    rb.heading("20. Conclusion")
    rb.paragraph(
        "Through systematic EDA and leak-free chronological and unseen-city validation, we identified and mitigated the severe "
        "quote_signal decoupling, sign-flipped weights, missing values, target outliers, and unseen-city cold-start risks. "
        "The resulting HistGradientBoostingRegressor RPM pipeline generalizes accurately ($59.79 Holdout Core MAE, $37.04 Unseen-City "
        "Core MAE), passes all submission and score.py checks, and produces clean, defensible predictions."
    )

    rb.close()
    print(f"Generated {pdf_path} ({pdf_path.stat().st_size:,} bytes, {rb.page_num} pages)")


if __name__ == "__main__":
    main()
