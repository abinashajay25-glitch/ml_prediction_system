"""
House Price Prediction System — Training, EDA & Evaluation Pipeline

Dataset: Real-world King County House Sales (`data/housing.csv`, 21,613 records,
Seattle metropolitan area, May 2014 - May 2015).

Model: Scikit-learn Linear Regression wrapped inside a leakage-free Pipeline
with StandardScaler (numeric features) + OneHotEncoder (ZIP code location).

Note on schema adaptation:
  The dataset provides area (sqft_living), bedrooms, bathrooms, floors,
  location (zipcode), derived property_age (sale year - yr_built), condition,
  grade, and waterfront. It does NOT include a separate parking column, so
  parking is intentionally excluded rather than fabricated.

Usage:
    python train_model.py
"""

from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# Paths & Feature Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "housing.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "house_price_model.pkl"
IMAGES_DIR = PROJECT_ROOT / "images"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"

NUMERIC_FEATURES = [
    "sqft_living",
    "bedrooms",
    "bathrooms",
    "floors",
    "property_age",
    "condition",
    "grade",
    "waterfront",
]
CATEGORICAL_FEATURES = ["zipcode"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "price"

# Columns irrelevant for prediction (unique listing ID / redundant fields).
IRRELEVANT_COLUMNS = ["id", "date", "yr_built", "yr_renovated", "lat", "long", "sqft_living15", "sqft_lot15"]


# ---------------------------------------------------------------------------
# Data Loading, Cleaning & Outlier Analysis
# ---------------------------------------------------------------------------

def load_and_clean_data(csv_path=DATA_PATH):
    """Load `housing.csv`, clean invalid entries, derive property_age, and audit."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Housing dataset not found at: {csv_path}")

    raw_df = pd.read_csv(csv_path)
    initial_rows = len(raw_df)
    initial_cols = len(raw_df.columns)
    missing_before = int(raw_df.isna().sum().sum())
    exact_duplicates = int(raw_df.duplicated().sum())
    duplicate_ids = int(raw_df["id"].duplicated().sum()) if "id" in raw_df.columns else 0

    df = raw_df.copy()

    # Remove exact duplicate rows if present.
    df = df.drop_duplicates().copy()

    # Derive property age at the time of sale (using 8-digit YYYYMMDD prefix).
    sale_year = pd.to_datetime(df["date"].astype(str).str[:8], format="%Y%m%d", errors="coerce").dt.year
    df["property_age"] = (sale_year - df["yr_built"]).clip(lower=0)

    # Convert zipcode to string so OneHotEncoder treats it as a categorical location.
    df["zipcode"] = df["zipcode"].astype(str).str.zfill(5)

    # Handle any missing values defensively (median for numeric, mode for categorical).
    for col in NUMERIC_FEATURES + [TARGET_COL]:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    if df["zipcode"].isna().any():
        df["zipcode"] = df["zipcode"].fillna(df["zipcode"].mode().iloc[0])

    # Identify and remove obvious data-entry anomalies (e.g., 0 bedrooms, 0 bathrooms, 33 bedrooms).
    invalid_bed_bath_mask = (
        (df["bedrooms"] < 1)
        | (df["bedrooms"] > 10)
        | (df["bathrooms"] <= 0)
        | (df["sqft_living"] <= 0)
        | (df[TARGET_COL] <= 0)
    )
    invalid_removed = int(invalid_bed_bath_mask.sum())
    df = df.loc[~invalid_bed_bath_mask].copy()

    # IQR Outlier Audit (documented and reported transparently; luxury homes are valid market sales).
    q1 = df[TARGET_COL].quantile(0.25)
    q3 = df[TARGET_COL].quantile(0.75)
    iqr = q3 - q1
    upper_bound = q3 + 1.5 * iqr
    lower_bound = max(0.0, q1 - 1.5 * iqr)
    iqr_price_outliers = int(((df[TARGET_COL] > upper_bound) | (df[TARGET_COL] < lower_bound)).sum())

    # Keep only model features + target (drop irrelevant columns like id/lat/long).
    clean_df = df[ALL_FEATURES + [TARGET_COL]].reset_index(drop=True)

    audit = {
        "initial_rows": int(initial_rows),
        "initial_cols": int(initial_cols),
        "missing_cells_before": missing_before,
        "exact_duplicates_removed": exact_duplicates,
        "resold_property_duplicate_ids": duplicate_ids,
        "invalid_records_removed": invalid_removed,
        "final_rows": int(len(clean_df)),
        "iqr_price_lower_bound": float(lower_bound),
        "iqr_price_upper_bound": float(upper_bound),
        "iqr_price_outliers_count": iqr_price_outliers,
        "unique_zipcodes": int(clean_df["zipcode"].nunique()),
        "price_min": float(clean_df[TARGET_COL].min()),
        "price_median": float(clean_df[TARGET_COL].median()),
        "price_mean": float(clean_df[TARGET_COL].mean()),
        "price_max": float(clean_df[TARGET_COL].max()),
    }
    return clean_df, audit


# ---------------------------------------------------------------------------
# Exploratory Data Analysis (EDA) Charts
# ---------------------------------------------------------------------------

def _usd_formatter(val, _pos):
    sign = "-" if val < 0 else ""
    abs_val = abs(val)
    if abs_val >= 1_000_000:
        return f"{sign}${abs_val / 1_000_000:.1f}M"
    if abs_val >= 1_000:
        return f"{sign}${abs_val / 1_000:.0f}K"
    return f"{sign}${abs_val:.0f}"


def generate_eda_charts(df, images_dir=IMAGES_DIR):
    """Create and save clean, high-resolution EDA visualizations."""
    images_dir = Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. House Price Distribution
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    sns.histplot(df["price"], bins=50, kde=True, color="#1D4ED8", ax=ax, alpha=0.65)
    median_p = df["price"].median()
    mean_p = df["price"].mean()
    ax.axvline(median_p, color="#059669", linestyle="--", linewidth=2, label=f"Median: ${median_p:,.0f}")
    ax.axvline(mean_p, color="#DC2626", linestyle="--", linewidth=2, label=f"Mean: ${mean_p:,.0f}")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_usd_formatter))
    ax.set_title("House Price Distribution (King County, n = {:,})".format(len(df)), fontweight="bold", pad=12)
    ax.set_xlabel("Sale Price (USD)")
    ax.set_ylabel("Number of Houses")
    ax.set_xlim(0, df["price"].quantile(0.995))
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(images_dir / "price_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Living Area vs. Price Scatter Plot (with trend line)
    sample_df = df.sample(n=min(4000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    sns.regplot(
        data=sample_df,
        x="sqft_living",
        y="price",
        scatter_kws={"alpha": 0.25, "s": 18, "color": "#2563EB"},
        line_kws={"color": "#DC2626", "linewidth": 2.2},
        ax=ax,
    )
    corr_val = df["sqft_living"].corr(df["price"])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_usd_formatter))
    ax.set_title(f"Living Area vs. Sale Price (Pearson r = {corr_val:.3f})", fontweight="bold", pad=12)
    ax.set_xlabel("Living Area (sq ft)")
    ax.set_ylabel("Sale Price (USD)")
    fig.tight_layout()
    fig.savefig(images_dir / "area_vs_price.png", dpi=150)
    plt.close(fig)

    # 3. Bedroom Count vs. Price
    bed_plot = df[df["bedrooms"] <= 7].copy()
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    sns.boxplot(data=bed_plot, x="bedrooms", y="price", color="#60A5FA", showfliers=False, ax=ax)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_usd_formatter))
    ax.set_title("Bedroom Count vs. Sale Price (1-7 Bedrooms, Fliers Hidden)", fontweight="bold", pad=12)
    ax.set_xlabel("Number of Bedrooms")
    ax.set_ylabel("Sale Price (USD)")
    fig.tight_layout()
    fig.savefig(images_dir / "bedrooms_vs_price.png", dpi=150)
    plt.close(fig)

    # 4. Top 15 Locations (ZIP Codes) by Average House Price
    zip_avg = (
        df.groupby("zipcode")["price"]
        .agg(["mean", "count"])
        .sort_values("mean", ascending=False)
        .head(15)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(zip_avg["zipcode"][::-1], zip_avg["mean"][::-1], color="#1E40AF")
    max_avg = float(zip_avg["mean"].max())
    for bar in bars:
        w = bar.get_width()
        ax.text(w + max_avg * 0.012, bar.get_y() + bar.get_height() / 2, f"${w / 1e6:.2f}M", va="center", fontsize=8.5)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_usd_formatter))
    ax.set_title("Top 15 Most Expensive Locations (ZIP Codes) by Average Price", fontweight="bold", pad=12)
    ax.set_xlabel("Average Sale Price (USD)")
    ax.set_ylabel("ZIP Code")
    ax.set_xlim(0, max_avg * 1.16)
    fig.tight_layout()
    fig.savefig(images_dir / "location_avg_price.png", dpi=150)
    plt.close(fig)

    # 5. Correlation Heatmap (numeric features + target)
    corr_cols = NUMERIC_FEATURES + [TARGET_COL]
    corr_matrix = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(9.5, 7))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        ax=ax,
        annot_kws={"size": 9},
    )
    ax.set_title("Feature Correlation Heatmap (Numeric Variables)", fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(images_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Model Training, Evaluation & Feature Importance
# ---------------------------------------------------------------------------

def build_pipeline():
    """Create a leakage-free preprocessing + Linear Regression Pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression()),
    ])


def train_and_evaluate(df, images_dir=IMAGES_DIR):
    """Split 80/20, fit Linear Regression, compute metrics, and save diagnostic plots."""
    X = df[ALL_FEATURES]
    y = df[TARGET_COL]

    # Strict ordering: split BEFORE fitting scalers/encoders.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    r2 = float(r2_score(y_test, y_pred))
    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(np.sqrt(mse))

    metrics = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "r2_score": r2,
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
    }

    # Feature importance via standardized numeric coefficients (magnitude & sign).
    reg = pipeline.named_steps["regressor"]
    num_coefs = reg.coef_[: len(NUMERIC_FEATURES)]
    coef_df = pd.DataFrame({
        "Feature": NUMERIC_FEATURES,
        "Coefficient": num_coefs,
        "Abs_Impact": np.abs(num_coefs),
    }).sort_values("Abs_Impact", ascending=True)

    images_dir = Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 6. Numeric Feature Impact (Standardized Coefficients)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    bar_colors = ["#059669" if c >= 0 else "#DC2626" for c in coef_df["Coefficient"]]
    bars = ax.barh(coef_df["Feature"], coef_df["Coefficient"], color=bar_colors)
    ax.axvline(0, color="#334155", linewidth=1)
    max_abs = float(coef_df["Abs_Impact"].max())
    for bar, val in zip(bars, coef_df["Coefficient"]):
        offset = max_abs * 0.02 if val >= 0 else -max_abs * 0.02
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"-${abs(val):,.0f}" if val < 0 else f"${val:,.0f}", va="center", ha=ha, fontsize=8.5)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_usd_formatter))
    ax.set_title("Linear Regression Standardized Coefficients (USD per 1 SD Change)", fontweight="bold", pad=12)
    ax.set_xlabel("Impact on Predicted House Price (USD)")
    ax.set_ylabel("Numeric Feature")
    ax.set_xlim(-max_abs * 1.28, max_abs * 1.28)
    fig.tight_layout()
    fig.savefig(images_dir / "feature_importance.png", dpi=150)
    plt.close(fig)

    # 7. Actual vs. Predicted Prices Scatter Plot
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    ax.scatter(y_test, y_pred, alpha=0.28, s=16, color="#1D4ED8", label="Test Predictions")
    upper = float(max(y_test.quantile(0.995), pd.Series(y_pred).quantile(0.995)))
    ax.plot([0, upper], [0, upper], color="#DC2626", linestyle="--", linewidth=2, label="Perfect Prediction (y = x)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_usd_formatter))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_usd_formatter))
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_title(
        f"Actual vs. Predicted House Prices (Test R² = {r2:.4f} | RMSE = ${rmse:,.0f})",
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Actual Sale Price (USD)")
    ax.set_ylabel("Predicted Sale Price (USD)")
    ax.legend(loc="upper left", frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(images_dir / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # Collect per-zipcode median/mean lookup for Streamlit comparisons.
    zipcode_stats = (
        df.groupby("zipcode")["price"]
        .agg(mean="mean", median="median", count="count")
        .round(2)
        .to_dict(orient="index")
    )

    sample_comparison = pd.DataFrame({
        "Actual": y_test.values[:8],
        "Predicted": np.round(y_pred[:8], 2),
        "Difference": np.round(y_pred[:8] - y_test.values[:8], 2),
    })

    return pipeline, metrics, coef_df.sort_values("Abs_Impact", ascending=False), zipcode_stats, sample_comparison


# ---------------------------------------------------------------------------
# Save Model Artifact
# ---------------------------------------------------------------------------

def save_artifacts(pipeline, audit, metrics, coef_df, zipcode_stats, df):
    """Save trained Pipeline + metadata via Joblib and metrics JSON."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    zipcodes_sorted = sorted(df["zipcode"].unique().tolist())

    feature_bounds = {
        "sqft_living": (int(df["sqft_living"].min()), int(df["sqft_living"].max()), int(df["sqft_living"].median())),
        "bedrooms": (int(df["bedrooms"].min()), int(df["bedrooms"].max()), int(df["bedrooms"].median())),
        "bathrooms": (float(df["bathrooms"].min()), float(df["bathrooms"].max()), float(df["bathrooms"].median())),
        "floors": (float(df["floors"].min()), float(df["floors"].max()), float(df["floors"].median())),
        "property_age": (int(df["property_age"].min()), int(df["property_age"].max()), int(df["property_age"].median())),
        "condition": (int(df["condition"].min()), int(df["condition"].max()), int(df["condition"].median())),
        "grade": (int(df["grade"].min()), int(df["grade"].max()), int(df["grade"].median())),
    }

    artifact = {
        "pipeline": pipeline,
        "model_name": "Linear Regression",
        "dataset_name": "King County House Sales (USA, 2014-2015)",
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "all_features": ALL_FEATURES,
        "zipcodes": zipcodes_sorted,
        "zipcode_stats": zipcode_stats,
        "feature_bounds": feature_bounds,
        "metrics": metrics,
        "audit": audit,
        "coefficients": coef_df.to_dict(orient="records"),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    joblib.dump(artifact, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(
        json.dumps(
            {
                "dataset_name": artifact["dataset_name"],
                "trained_at_utc": artifact["trained_at_utc"],
                "audit": audit,
                "metrics": metrics,
                "numeric_coefficients": artifact["coefficients"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return MODEL_PATH.stat().st_size


def main():
    clean_df, audit = load_and_clean_data(DATA_PATH)
    print("=" * 68)
    print("DATA CLEANING & OUTLIER AUDIT")
    print("=" * 68)
    print(f"Initial rows / cols        : {audit['initial_rows']:,} / {audit['initial_cols']}")
    print(f"Missing cells before clean : {audit['missing_cells_before']}")
    print(f"Exact duplicates removed   : {audit['exact_duplicates_removed']}")
    print(f"Resold property IDs noted  : {audit['resold_property_duplicate_ids']} (kept as valid sales)")
    print(f"Invalid rows removed       : {audit['invalid_records_removed']} (0/33 bed, 0 bath, etc.)")
    print(f"IQR price outliers (>upper): {audit['iqr_price_outliers_count']:,} (upper=${audit['iqr_price_upper_bound']:,.0f}, valid luxury sales kept)")
    print(f"Final clean rows           : {audit['final_rows']:,}")
    print(f"Unique ZIP codes           : {audit['unique_zipcodes']}")
    print(f"Price range                : ${audit['price_min']:,.0f} to ${audit['price_max']:,.0f}")
    print("=" * 68)

    generate_eda_charts(clean_df)
    pipeline, metrics, coef_df, zipcode_stats, sample_cmp = train_and_evaluate(clean_df)
    size_bytes = save_artifacts(pipeline, audit, metrics, coef_df, zipcode_stats, clean_df)

    print("\n" + "=" * 68)
    print("LINEAR REGRESSION EVALUATION (80/20 SPLIT)")
    print("=" * 68)
    print(f"Train / Test rows : {metrics['train_rows']:,} / {metrics['test_rows']:,}")
    print(f"R² Score          : {metrics['r2_score']:.4f}")
    print(f"MAE               : ${metrics['mae']:,.2f}")
    print(f"MSE               : {metrics['mse']:,.2f}")
    print(f"RMSE              : ${metrics['rmse']:,.2f}")
    print("=" * 68)

    print("\nStandardized Numeric Feature Coefficients (sorted by magnitude):")
    print(coef_df.to_string(index=False))

    print("\nSample Actual vs. Predicted Prices (Test Set):")
    print(sample_cmp.to_string(index=False))

    print(f"\nSaved model bundle to: {MODEL_PATH} ({size_bytes / 1024:.1f} KB)")
    print(f"Saved metrics JSON to: {METRICS_PATH}")
    print(f"Saved 7 EDA/model charts to: {IMAGES_DIR}")


if __name__ == "__main__":
    main()
