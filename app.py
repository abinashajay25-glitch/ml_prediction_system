"""
SmartHome AI — House Price Prediction Dashboard
Built with Streamlit + Scikit-learn (Linear Regression Pipeline)

Run locally:
    streamlit run app.py
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import streamlit as st


# ---------------------------------------------------------------------------
# Paths & Page Config
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "house_price_model.pkl"
IMAGES_DIR = PROJECT_ROOT / "images"

CONDITION_LABELS = {
    1: "1 — Poor",
    2: "2 — Fair",
    3: "3 — Average",
    4: "4 — Good",
    5: "5 — Excellent",
}

st.set_page_config(
    page_title="SmartHome AI — House Price Prediction",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Styling (clean navy / indigo / emerald palette)
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
        .hero-card {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #2563EB 100%);
            padding: 1.4rem 1.7rem;
            border-radius: 14px;
            color: #FFFFFF;
            margin-bottom: 1.1rem;
        }
        .hero-card h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.85rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .hero-card p {
            margin: 0;
            color: #E2E8F0;
            font-size: 0.98rem;
        }
        .result-banner {
            background: linear-gradient(135deg, #064E3B 0%, #059669 100%);
            padding: 1.25rem 1.5rem;
            border-radius: 14px;
            color: #FFFFFF;
            margin-bottom: 1rem;
        }
        .result-label {
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #D1FAE5;
            margin-bottom: 0.2rem;
        }
        .result-price {
            font-size: 2.3rem;
            font-weight: 800;
            margin: 0;
            color: #FFFFFF;
        }
        .result-sub {
            font-size: 0.92rem;
            color: #ECFDF5;
            margin-top: 0.25rem;
        }
        .section-note {
            font-size: 0.85rem;
            color: #64748B;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Loader
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading trained Linear Regression model...")
def load_artifact(path):
    p = Path(path)
    if not p.exists():
        return None
    return joblib.load(p)


def usd_tick(val, _pos):
    if val >= 1_000_000:
        return f"${val / 1_000_000:.1f}M"
    if val >= 1_000:
        return f"${val / 1_000:.0f}K"
    return f"${val:.0f}"


def render_price_comparison_chart(estimated, zipcode, zip_stats, overall_mean):
    """Plot predicted price against selected ZIP code average/median and county mean."""
    zip_mean = zip_stats[zipcode]["mean"]
    zip_median = zip_stats[zipcode]["median"]

    labels = ["Your Estimate", f"ZIP {zipcode}\nMedian", f"ZIP {zipcode}\nAverage", "King County\nAverage"]
    values = [estimated, zip_median, zip_mean, overall_mean]
    colors = ["#059669", "#3B82F6", "#1E3A8A", "#64748B"]

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    bars = ax.bar(labels, values, color=colors, width=0.56)
    max_val = max(values) if max(values) > 0 else 1
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max_val * 0.025,
            f"${val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#0F172A",
        )
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(usd_tick))
    ax.set_ylim(0, max_val * 1.22)
    ax.set_ylabel("Price (USD)")
    ax.set_title("Price Estimate vs. Local Market Benchmarks", fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def render_predict_page(artifact):
    bounds = artifact["feature_bounds"]
    zipcodes = artifact["zipcodes"]
    zip_stats = artifact["zipcode_stats"]
    overall_mean = artifact["audit"]["price_mean"]
    pipeline = artifact["pipeline"]
    metrics = artifact["metrics"]

    # Quick top KPI strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Clean Records", f"{artifact['audit']['final_rows']:,}")
    k2.metric("Test R² Score", f"{metrics['r2_score']:.4f}")
    k3.metric("Test MAE", f"${metrics['mae']:,.0f}")
    k4.metric("Locations Covered", f"{len(zipcodes)} ZIP Codes")

    st.markdown("---")
    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.subheader("Property Specifications")
        with st.form("prediction_form"):
            c1, c2 = st.columns(2)
            with c1:
                sqft_living = st.number_input(
                    "Living Area (sq ft)",
                    min_value=int(bounds["sqft_living"][0]),
                    max_value=int(bounds["sqft_living"][1]),
                    value=2100,
                    step=10,
                    help="Interior living area in square feet.",
                )
                bedrooms = st.number_input(
                    "Bedrooms",
                    min_value=int(bounds["bedrooms"][0]),
                    max_value=int(bounds["bedrooms"][1]),
                    value=3,
                    step=1,
                )
                bathrooms = st.number_input(
                    "Bathrooms",
                    min_value=float(bounds["bathrooms"][0]),
                    max_value=float(bounds["bathrooms"][1]),
                    value=2.25,
                    step=0.25,
                )
                floors = st.selectbox(
                    "Floors",
                    options=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
                    index=2,
                )
            with c2:
                default_zip = "98103" if "98103" in zipcodes else zipcodes[0]
                zipcode = st.selectbox(
                    "Location (ZIP Code)",
                    options=zipcodes,
                    index=zipcodes.index(default_zip),
                    help="King County (Seattle area) ZIP code.",
                )
                property_age = st.slider(
                    "Property Age (years)",
                    min_value=int(bounds["property_age"][0]),
                    max_value=int(bounds["property_age"][1]),
                    value=20,
                    step=1,
                )
                condition = st.selectbox(
                    "Property Condition",
                    options=[1, 2, 3, 4, 5],
                    index=2,
                    format_func=lambda v: CONDITION_LABELS[v],
                )
                waterfront_choice = st.selectbox(
                    "Waterfront View",
                    options=["No", "Yes"],
                    index=0,
                )

            grade = st.slider(
                "Construction & Design Grade (1 = Low, 13 = Luxury)",
                min_value=int(bounds["grade"][0]),
                max_value=int(bounds["grade"][1]),
                value=8,
                step=1,
            )

            submitted = st.form_submit_button(
                "🔮 Predict House Price",
                type="primary",
                use_container_width=True,
            )

        st.markdown(
            "<p class='section-note'>ℹ️ Only features present in the real King County dataset "
            "are shown. Parking spaces are not recorded in this dataset and are intentionally excluded.</p>",
            unsafe_allow_html=True,
        )

    input_row = pd.DataFrame([{
        "sqft_living": sqft_living,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "floors": floors,
        "property_age": property_age,
        "condition": condition,
        "grade": grade,
        "waterfront": 1 if waterfront_choice == "Yes" else 0,
        "zipcode": str(zipcode),
    }])

    # Validate inputs & compute prediction (renders default sample immediately + updates on submit).
    raw_pred = float(pipeline.predict(input_row)[0])
    estimated_price = max(raw_pred, float(artifact["audit"]["price_min"]))
    price_per_sqft = estimated_price / sqft_living if sqft_living > 0 else 0.0
    zip_mean = zip_stats[zipcode]["mean"]
    pct_diff = ((estimated_price - zip_mean) / zip_mean) * 100 if zip_mean > 0 else 0.0

    with right_col:
        st.subheader("Prediction Summary")
        if raw_pred < float(artifact["audit"]["price_min"]):
            st.warning(
                "For this unusual combination of inputs, the linear model extrapolated below the "
                "dataset's minimum observed sale price; the displayed estimate is floored for realism."
            )

        st.markdown(
            f"""
            <div class="result-banner">
                <div class="result-label">Estimated Selling Price</div>
                <div class="result-price">${estimated_price:,.0f}</div>
                <div class="result-sub">
                    Approx. ${price_per_sqft:,.0f} / sq ft &nbsp;•&nbsp;
                    {abs(pct_diff):.1f}% {"above" if pct_diff >= 0 else "below"} ZIP {zipcode} average
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Compact selected property summary
        s1, s2, s3 = st.columns(3)
        s1.metric("Area / Floors", f"{sqft_living:,} sqft", f"{floors:g} floor(s)", delta_color="off")
        s2.metric("Beds / Baths", f"{bedrooms} BD", f"{bathrooms:g} BA", delta_color="off")
        s3.metric("Age / Grade", f"{property_age} yrs", f"Grade {grade}/13", delta_color="off")

        fig = render_price_comparison_chart(estimated_price, zipcode, zip_stats, overall_mean)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        if submitted:
            st.toast("House price prediction updated!", icon="✅")


def render_eda_page(artifact):
    audit = artifact["audit"]
    st.subheader("Exploratory Data Analysis — Key Findings")
    st.write(
        f"Dataset: **{artifact['dataset_name']}** — **{audit['final_rows']:,} cleaned home sales** "
        f"across **{audit['unique_zipcodes']} ZIP codes** "
        f"(price range: **${audit['price_min']:,.0f}** to **${audit['price_max']:,.0f}**)."
    )

    chart_items = [
        (
            "price_distribution.png",
            "1. House Price Distribution",
            "Sale prices are right-skewed: half of all homes sold below the median price "
            f"(${audit['price_median']:,.0f}), while luxury waterfront properties pull the mean "
            f"higher (${audit['price_mean']:,.0f}).",
        ),
        (
            "area_vs_price.png",
            "2. Living Area vs. Sale Price",
            "Living area (`sqft_living`) shows a strong positive linear relationship with sale price, "
            "making it one of the most influential predictors in our model.",
        ),
        (
            "bedrooms_vs_price.png",
            "3. Bedroom Count vs. Sale Price",
            "Median prices rise steadily from 1 to 5–6 bedrooms, though variance widens for larger "
            "homes due to location and construction quality.",
        ),
        (
            "location_avg_price.png",
            "4. Top 15 Locations (ZIP Codes) by Average Price",
            "Location matters dramatically: prime waterfront and Eastside ZIP codes command average "
            "prices well above the county-wide mean, justifying One-Hot Encoding of ZIP codes.",
        ),
        (
            "correlation_heatmap.png",
            "5. Numeric Feature Correlation Heatmap",
            "`sqft_living`, `grade`, and `bathrooms` show the strongest positive correlations with "
            "`price`, confirming linear modeling captures substantial signal.",
        ),
    ]

    for filename, title, note in chart_items:
        img_path = IMAGES_DIR / filename
        if img_path.exists():
            st.markdown(f"#### {title}")
            st.image(str(img_path), use_container_width=True)
            st.info(note)


def render_performance_page(artifact):
    metrics = artifact["metrics"]
    audit = artifact["audit"]

    st.subheader("Linear Regression Model Performance")
    st.write(
        f"Evaluated on a held-out **20% test split** (**{metrics['test_rows']:,} unseen properties**) "
        f"trained on **{metrics['train_rows']:,} properties** using a leakage-free "
        "`StandardScaler + OneHotEncoder + LinearRegression` pipeline."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R² Score", f"{metrics['r2_score']:.4f}")
    m2.metric("MAE", f"${metrics['mae']:,.0f}")
    m3.metric("MSE", f"{metrics['mse']:,.0f}")
    m4.metric("RMSE", f"${metrics['rmse']:,.0f}")

    st.markdown("---")
    c1, c2 = st.columns(2)
    avp = IMAGES_DIR / "actual_vs_predicted.png"
    imp = IMAGES_DIR / "feature_importance.png"
    if avp.exists():
        c1.markdown("#### Actual vs. Predicted Prices")
        c1.image(str(avp), use_container_width=True)
    if imp.exists():
        c2.markdown("#### Standardized Feature Coefficients")
        c2.image(str(imp), use_container_width=True)

    st.markdown("#### Numeric Coefficient Table (USD change per +1 SD)")
    coef_df = pd.DataFrame(artifact["coefficients"])
    coef_df["Coefficient"] = coef_df["Coefficient"].map(lambda v: f"${v:,.2f}")
    coef_df["Abs_Impact"] = coef_df["Abs_Impact"].map(lambda v: f"${v:,.2f}")
    st.dataframe(coef_df, use_container_width=True, hide_index=True)

    st.caption(
        f"Data Audit: {audit['initial_rows']:,} raw rows → {audit['invalid_records_removed']} invalid "
        f"records removed → {audit['final_rows']:,} clean records | "
        f"{audit['iqr_price_outliers_count']:,} IQR high-price luxury outliers retained as valid sales."
    )


# ---------------------------------------------------------------------------
# App Entry Point
# ---------------------------------------------------------------------------

def main():
    st.markdown(
        """
        <div class="hero-card">
            <h1>🏡 SmartHome AI — House Price Prediction</h1>
            <p>Real-world King County (Seattle area) property valuation powered by Scikit-learn Linear Regression</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    artifact = load_artifact(MODEL_PATH)
    if artifact is None:
        st.error(
            "Model file not found at `models/house_price_model.pkl`. "
            "Run `python train_model.py` first to train and save the model."
        )
        st.stop()

    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Go to",
            ["🔮 Predict Price", "📊 EDA & Insights", "⚙️ Model Performance"],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown("**Dataset:** King County House Sales (2014–2015)")
        st.markdown(f"**Clean Records:** {artifact['audit']['final_rows']:,}")
        st.markdown("**Algorithm:** Linear Regression")
        st.markdown("**Preprocessing:** StandardScaler + OneHotEncoder")
        st.caption(
            "Predictions represent historical King County USD estimates and should be "
            "used for educational / analytical purposes."
        )

    if page == "🔮 Predict Price":
        render_predict_page(artifact)
    elif page == "📊 EDA & Insights":
        render_eda_page(artifact)
    else:
        render_performance_page(artifact)


if __name__ == "__main__":
    main()
