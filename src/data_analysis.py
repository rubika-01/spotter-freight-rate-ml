"""Exploratory Data Analysis and Data Quality Diagnostics for Spotter Freight Rate Assessment."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("reports/.mplconfig").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "reports" / "figures"


def haversine_miles(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    """Compute great-circle distance in statute miles between lat/lon coordinates."""
    radius_miles = 3958.8
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * radius_miles * np.arcsin(np.sqrt(a))


def flag_rate_outliers(df: pd.DataFrame) -> pd.Series:
    """Identify extreme target outliers relative to equipment-distance median RPM."""
    rpm = df["posted_rate"] / df["distance"]
    dist_bins = pd.qcut(df["distance"], q=10, duplicates="drop")
    expected_rpm = df.groupby(["equipment", dist_bins], observed=False)[
        "posted_rate"
    ].transform(lambda s: (s / df.loc[s.index, "distance"]).median())
    ratio = rpm / expected_rpm
    return (ratio < 0.55) | (ratio > 1.8)


def plot_target_distribution(tr: pd.DataFrame, is_outlier: pd.Series) -> None:
    """Plot posted_rate and rate-per-mile distributions highlighting extreme outliers."""
    rpm = tr["posted_rate"] / tr["distance"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=160)

    axes[0].hist(tr["posted_rate"], bins=60, color="#064A56", alpha=0.85, edgecolor="white")
    axes[0].set_title("Posted Rate Distribution (Raw)", fontweight="bold")
    axes[0].set_xlabel("Posted Rate ($)")
    axes[0].set_ylabel("Load Count")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].hist(
        np.log1p(tr["posted_rate"]), bins=60, color="#1F7A8C", alpha=0.85, edgecolor="white"
    )
    axes[1].set_title("Log-Transformed Posted Rate", fontweight="bold")
    axes[1].set_xlabel("log(1 + Posted Rate)")
    axes[1].set_ylabel("Load Count")
    axes[1].grid(axis="y", alpha=0.3)

    clean_rpm = rpm[~is_outlier]
    out_rpm = rpm[is_outlier]
    bins = np.linspace(0, min(15.0, rpm.max()), 65)
    axes[2].hist(clean_rpm, bins=bins, color="#064A56", alpha=0.85, label=f"Core (n={len(clean_rpm):,})")
    axes[2].hist(out_rpm, bins=bins, color="#D1495B", alpha=0.9, label=f"Outliers (n={len(out_rpm):,})")
    axes[2].set_title("Rate per Mile: Core vs. Outliers", fontweight="bold")
    axes[2].set_xlabel("Rate per Mile ($/mile)")
    axes[2].set_ylabel("Load Count")
    axes[2].legend(frameon=False)
    axes[2].grid(axis="y", alpha=0.3)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Target Variable Analysis (train-test.csv, n = 48,000)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "target_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_quote_signal_regime_shift(tr: pd.DataFrame, va: pd.DataFrame) -> None:
    """Plot monthly correlation of quote_signal with RPM and distance across 2025."""
    tr = tr.copy()
    va = va.copy()
    tr["rpm"] = tr["posted_rate"] / tr["distance"]
    tr["ym"] = tr["date"].dt.to_period("M").astype(str)
    va["ym"] = va["date"].dt.to_period("M").astype(str)

    tr_stats = tr.groupby("ym").apply(
        lambda g: pd.Series(
            {
                "corr_rpm_qs": g["rpm"].corr(g["quote_signal"]),
                "corr_qs_dist": g["quote_signal"].corr(g["distance"]),
            }
        ),
        include_groups=False,
    )
    va_stats = va.groupby("ym").apply(
        lambda g: pd.Series(
            {
                "corr_rpm_qs": np.nan,
                "corr_qs_dist": g["quote_signal"].corr(g["distance"]),
            }
        ),
        include_groups=False,
    )
    all_stats = pd.concat([tr_stats, va_stats])

    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=160)
    x = np.arange(len(all_stats))
    width = 0.36

    ax.bar(
        x - width / 2,
        all_stats["corr_qs_dist"],
        width=width,
        color="#2E86AB",
        label="corr(quote_signal, distance) [Train & Val]",
    )
    ax.bar(
        x + width / 2,
        all_stats["corr_rpm_qs"].fillna(0),
        width=width,
        color="#D1495B",
        alpha=0.85,
        label="corr(quote_signal, rate_per_mile) [Train only]",
    )
    ax.axhline(0, color="#333333", linewidth=0.9)
    ax.axvline(9.5, color="#555555", linestyle="--", linewidth=1.1)
    ax.text(9.65, 0.72, "Validation\n(Nov-Dec)", fontsize=9, color="#444444")
    ax.set_xticks(x)
    ax.set_xticklabels(all_stats.index, rotation=30)
    ax.set_ylim(-0.85, 0.88)
    ax.set_ylabel("Pearson Correlation")
    ax.set_title(
        "quote_signal Regime Shifts: Sign Flips in Apr/May/Jul/Oct & Decoupling in Aug/Nov/Dec",
        fontweight="bold",
        loc="left",
    )
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "quote_signal_regime_shift.png", bbox_inches="tight")
    plt.close(fig)


def plot_temporal_market_dynamics(tr: pd.DataFrame, va: pd.DataFrame, is_outlier: pd.Series) -> None:
    """Plot weekly market_index (Jan-Dec) vs clean rate-per-mile (Jan-Oct) and day-of-week effect."""
    tr_clean = tr[~is_outlier].copy()
    tr_clean["rpm"] = tr_clean["posted_rate"] / tr_clean["distance"]
    tr_clean["dow"] = tr_clean["date"].dt.dayofweek

    tr_weekly = tr_clean.set_index("date").resample("W").agg(
        rpm=("rpm", "mean"), market_index=("market_index", "mean")
    )
    va_weekly = va.set_index("date").resample("W").agg(market_index=("market_index", "mean"))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=160, gridspec_kw={"width_ratios": [2.2, 1]})

    ax1 = axes[0]
    ax1_r = ax1.twinx()
    l1 = ax1.plot(
        tr_weekly.index,
        tr_weekly["rpm"],
        color="#064A56",
        linewidth=2.2,
        label="Clean Mean RPM ($/mi, Train)",
    )
    l2 = ax1_r.plot(
        tr_weekly.index,
        tr_weekly["market_index"],
        color="#E07A5F",
        linewidth=2.0,
        linestyle="--",
        label="Market Index (Train)",
    )
    l3 = ax1_r.plot(
        va_weekly.index,
        va_weekly["market_index"],
        color="#D1495B",
        linewidth=2.2,
        linestyle=":",
        marker="o",
        markersize=3.5,
        label="Market Index (Validation)",
    )
    ax1.axvline(pd.Timestamp("2025-11-01"), color="#555555", linestyle="-.", linewidth=1.0)
    ax1.set_title("Weekly Clean Rate per Mile & Market Index (2025)", fontweight="bold")
    ax1.set_ylabel("Clean Rate per Mile ($/mi)", color="#064A56")
    ax1_r.set_ylabel("Market Index", color="#D1495B")
    ax1.tick_params(axis="x", rotation=25)
    ax1.grid(axis="y", alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1_r.spines["top"].set_visible(False)
    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

    dow_stats = tr_clean.groupby("dow")["rpm"].mean()
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    axes[1].bar(dow_names, dow_stats.values, color="#1F7A8C", alpha=0.9)
    axes[1].set_ylim(dow_stats.min() * 0.985, dow_stats.max() * 1.01)
    axes[1].set_title("Mean Clean RPM by Day of Week", fontweight="bold")
    axes[1].set_ylabel("Mean Rate per Mile ($/mi)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "temporal_market_dynamics.png", bbox_inches="tight")
    plt.close(fig)


def plot_freight_drivers_and_anomalies(tr: pd.DataFrame, va: pd.DataFrame, is_outlier: pd.Series) -> None:
    """Plot distance/equipment effects, weight sign anomaly, and geographic coverage."""
    tr_clean = tr[~is_outlier].copy()
    tr_clean["rpm"] = tr_clean["posted_rate"] / tr_clean["distance"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    colors = {"Dry Van": "#064A56", "Flatbed": "#E07A5F", "Reefer": "#2E86AB"}

    # (a) Posted rate vs distance by equipment (sample for readability)
    sample = tr_clean.sample(min(4000, len(tr_clean)), random_state=42)
    for eq, grp in sample.groupby("equipment"):
        axes[0, 0].scatter(
            grp["distance"],
            grp["posted_rate"],
            s=8,
            alpha=0.35,
            color=colors[eq],
            label=eq,
        )
    axes[0, 0].set_title("Posted Rate vs. Distance by Equipment (Clean Core)", fontweight="bold")
    axes[0, 0].set_xlabel("Distance (miles)")
    axes[0, 0].set_ylabel("Posted Rate ($)")
    axes[0, 0].legend(frameon=False, markerscale=2)
    axes[0, 0].grid(alpha=0.25)

    # (b) Binned RPM vs distance by equipment
    bins = np.linspace(70, 3400, 18)
    tr_clean["dist_bin"] = pd.cut(tr_clean["distance"], bins=bins)
    for eq, grp in tr_clean.groupby("equipment"):
        curve = grp.groupby("dist_bin", observed=False).agg(
            d=("distance", "mean"), rpm=("rpm", "mean")
        ).dropna()
        axes[0, 1].plot(curve["d"], curve["rpm"], marker="o", markersize=4, linewidth=2, color=colors[eq], label=eq)
    axes[0, 1].set_title("Rate per Mile Taper Across Haul Distance", fontweight="bold")
    axes[0, 1].set_xlabel("Distance (miles)")
    axes[0, 1].set_ylabel("Mean Rate per Mile ($/mile)")
    axes[0, 1].legend(frameon=False)
    axes[0, 1].grid(alpha=0.25)

    # (c) Weight sign anomaly
    w_valid = tr_clean.dropna(subset=["weight"]).copy()
    pos_w = w_valid[w_valid["weight"] > 0].sample(min(2000, (w_valid["weight"] > 0).sum()), random_state=42)
    neg_w = w_valid[w_valid["weight"] < 0]
    axes[1, 0].scatter(pos_w["weight"], pos_w["rpm"], s=8, alpha=0.25, color="#064A56", label=f"Positive weight (n={(w_valid['weight']>0).sum():,})")
    axes[1, 0].scatter(neg_w["weight"], neg_w["rpm"], s=14, alpha=0.75, color="#D1495B", label=f"Negative weight anomaly (n={len(neg_w):,})")
    axes[1, 0].axvline(0, color="#333333", linestyle="--", linewidth=1)
    axes[1, 0].set_title("Weight Data-Quality Anomaly: Sign-Flipped Weights", fontweight="bold")
    axes[1, 0].set_xlabel("Weight (lb)")
    axes[1, 0].set_ylabel("Rate per Mile ($/mile)")
    axes[1, 0].legend(frameon=False, markerscale=1.5)
    axes[1, 0].grid(alpha=0.25)

    # (d) Geographic city overlap: seen vs 8 unseen cities in validation
    tr_cities = tr[["pickup", "pickup_lat", "pickup_lon"]].drop_duplicates()
    va_cities = va[["pickup", "pickup_lat", "pickup_lon"]].drop_duplicates()
    unseen = va_cities[~va_cities["pickup"].isin(tr_cities["pickup"])]
    axes[1, 1].scatter(tr_cities["pickup_lon"], tr_cities["pickup_lat"], s=45, color="#064A56", label=f"Seen Cities (n={len(tr_cities)})")
    axes[1, 1].scatter(unseen["pickup_lon"], unseen["pickup_lat"], s=95, marker="^", color="#D1495B", label=f"Unseen Val Cities (n={len(unseen)})")
    for _, row in unseen.iterrows():
        axes[1, 1].annotate(row["pickup"], (row["pickup_lon"], row["pickup_lat"]), xytext=(4, 4), textcoords="offset points", fontsize=8, color="#8B1E2E")
    axes[1, 1].set_title("City Coordinates: 64 Training vs. 8 Unseen Validation Cities", fontweight="bold")
    axes[1, 1].set_xlabel("Longitude")
    axes[1, 1].set_ylabel("Latitude")
    axes[1, 1].legend(frameon=False)
    axes[1, 1].grid(alpha=0.25)

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "freight_drivers_and_anomalies.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(ROOT / "train-test.csv")
    va = pd.read_csv(ROOT / "validation.csv")
    tr["date"] = pd.to_datetime(tr["date"])
    va["date"] = pd.to_datetime(va["date"])

    tr["haversine_miles"] = haversine_miles(
        tr["pickup_lat"], tr["pickup_lon"], tr["delivery_lat"], tr["delivery_lon"]
    )
    va["haversine_miles"] = haversine_miles(
        va["pickup_lat"], va["pickup_lon"], va["delivery_lat"], va["delivery_lon"]
    )
    is_outlier = flag_rate_outliers(tr)

    plot_target_distribution(tr, is_outlier)
    plot_quote_signal_regime_shift(tr, va)
    plot_temporal_market_dynamics(tr, va, is_outlier)
    plot_freight_drivers_and_anomalies(tr, va, is_outlier)

    print(f"Generated 4 EDA charts in {FIGURES_DIR}")
    print(f"Flagged extreme target outliers in train-test.csv: {is_outlier.sum()} / {len(tr)} ({is_outlier.mean()*100:.2f}%)")
    print(f"Train haversine circuity median: {(tr['distance']/tr['haversine_miles']).median():.4f}")
    print(f"Val haversine circuity median: {(va['distance']/va['haversine_miles']).median():.4f}")


if __name__ == "__main__":
    main()
