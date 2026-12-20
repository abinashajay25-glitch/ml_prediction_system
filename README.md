# 🏡 SmartHome AI — House Price Prediction System Using Machine Learning

An end-to-end **Machine Learning & Data Science** project that predicts residential property selling prices using **Scikit-learn Linear Regression**, trained on **21,595 real-world King County (Seattle area) home sales** and served through a modern, interactive **Streamlit** dashboard.

![SmartHome AI Dashboard Preview](images/dashboard_preview.png)

---

## Project Introduction & Problem Statement

Estimating fair market value for a residential property is challenging because sale prices depend simultaneously on living space, construction quality, neighborhood demand, property age, and amenities. Manual estimates are subjective and slow.

**SmartHome AI** solves this problem by learning price relationships directly from historical real-estate sales data and delivering transparent, instant price estimates along with local market benchmarks.

## Objectives

- Clean, audit, and analyze a real-world housing sales dataset with honest outlier reporting.
- Engineer a leakage-free **Linear Regression** pipeline (`StandardScaler` + `OneHotEncoder`).
- Evaluate performance rigorously using **R²**, **MAE**, **MSE**, and **RMSE**.
- Deploy the saved Joblib pipeline inside a polished, multi-page **Streamlit** dashboard.
- Provide reproducible documentation, a Colab/Jupyter notebook, and deployment instructions.

## Dataset Information & Source

- **Dataset:** King County House Sales (Seattle metropolitan area, May 2014 – May 2015)
- **File:** `data/housing.csv` (`21,613` raw records, `21` columns, `2.5 MB`)
- **Public Mirror Used:** [`moderndive/moderndive` (`kc_house_data.csv`)](https://raw.githubusercontent.com/moderndive/moderndive/master/data-raw/kc_house_data.csv) (originally published on Kaggle as *House Sales in King County, USA*).
- **Schema Adaptation Note:**
  - **Included real features (9):** `sqft_living`, `bedrooms`, `bathrooms`, `floors`, derived `property_age` (`sale_year - yr_built`), `condition`, `grade`, `waterfront`, and `zipcode` (70 locations).
  - **Excluded unsupported feature:** `Parking` is **not recorded** in this dataset and is intentionally omitted from both the model and the Streamlit form rather than fabricated.

## Technologies Used

- **Python 3.10+** (tested on **Python 3.13.5**)
- **Pandas & NumPy** — Data loading, feature engineering, outlier audits
- **Matplotlib & Seaborn** — EDA and diagnostic visualizations
- **Scikit-learn** — `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `Pipeline`, `LinearRegression`, and regression metrics
- **Joblib** — Model serialization (`models/house_price_model.pkl`)
- **Streamlit** — Interactive multi-page web dashboard (`app.py`)
- **Google Colab / Jupyter Notebook** — Interactive analysis (`notebooks/house_price_analysis.ipynb`)

## Project Structure

```text
house-price-prediction/
├── app.py                              # SmartHome AI Streamlit web application
├── train_model.py                      # Cleaning, EDA, training, evaluation & model export
├── requirements.txt                    # Project dependencies
├── README.md                           # Documentation & real results
├── .gitignore                          # Git ignore rules
├── data/
│   └── housing.csv                     # King County House Sales dataset (21,613 rows)
├── models/
│   ├── house_price_model.pkl           # Saved Joblib Pipeline + metadata (5.1 KB)
│   └── metrics.json                    # Real evaluation & audit snapshot
├── notebooks/
│   └── house_price_analysis.ipynb      # Complete Colab / Jupyter notebook
└── images/
    ├── dashboard_preview.png           # Live Streamlit dashboard screenshot
    ├── price_distribution.png
    ├── area_vs_price.png
    ├── bedrooms_vs_price.png
    ├── location_avg_price.png
    ├── correlation_heatmap.png
    ├── feature_importance.png
    └── actual_vs_predicted.png
```

## Data Preprocessing & Outlier Audit

Executed in `train_model.py` (`load_and_clean_data()`):

- **Raw records:** `21,613` rows × `21` columns (`0` missing cells, `0` exact duplicate rows)
- **Resold properties:** `177` repeated `id` entries represent valid sales on different dates (kept)
- **Invalid entries removed:** `18` rows (`bedrooms == 0`, `bathrooms == 0`, or the `bedrooms == 33` data-entry error)
- **Feature engineering:** Derived `property_age = sale_year - yr_built` (clipped at `>= 0`); converted `zipcode` to categorical string (`70` unique ZIP codes)
- **Outlier audit (IQR method):** `1,145` luxury sales above `$1,129,500` were flagged and **retained** as genuine market sales
- **Irrelevant columns dropped:** `id`, `date`, `yr_built`, `yr_renovated`, `lat`, `long`, `sqft_living15`, `sqft_lot15`
- **Final clean dataset:** **`21,595` properties** (price range: **`$78,000`** to **`$7,700,000`**)

## EDA Findings

| Visualization | Key Observation |
| --- | --- |
| [Price Distribution](images/price_distribution.png) | Right-skewed market: median price is **$450,000**, while luxury properties pull the mean to **$540,199**. |
| [Area vs. Price](images/area_vs_price.png) | `sqft_living` displays a strong positive linear relationship with sale price. |
| [Bedrooms vs. Price](images/bedrooms_vs_price.png) | Median price rises steadily from 1 to 5–6 bedrooms with wider variance for larger homes. |
| [Top 15 Locations](images/location_avg_price.png) | Prime ZIP codes command dramatically higher average prices, motivating `OneHotEncoder(zipcode)`. |
| [Correlation Heatmap](images/correlation_heatmap.png) | `sqft_living`, `grade`, and `bathrooms` have the strongest positive correlations with `price`. |

## Model Training Methodology & Actual Results

- **Train / Test Split:** `80% / 20%` (`17,276` train / `4,319` held-out test, `random_state=42`) performed **before** fitting scalers or encoders (zero data leakage).
- **Pipeline:** `ColumnTransformer([StandardScaler(numeric), OneHotEncoder(zipcode)])` → `LinearRegression()`.

| Metric | Actual Test-Set Result (`n = 4,319`) |
| --- | :---: |
| **R² Score** | **`0.7833`** |
| **Mean Absolute Error (MAE)** | **`$100,781.93`** |
| **Mean Squared Error (MSE)** | **`28,452,602,153.13`** |
| **Root Mean Squared Error (RMSE)** | **`$168,678.99`** |

**Honest Model Interpretation:** Linear Regression explains **78.33%** of price variance on unseen real-world home sales. RMSE (`$168,679`) is higher than MAE (`$100,782`) because errors on multi-million-dollar luxury properties carry a larger squared penalty. Interestingly, `bedrooms` shows a negative standardized coefficient (`-$31,359`) when holding `sqft_living` constant — a classic real-estate effect where dividing the same floor area into more bedrooms yields smaller rooms.

### Model Diagnostics

![Actual vs. Predicted Prices](images/actual_vs_predicted.png)
![Standardized Feature Coefficients](images/feature_importance.png)

## Installation & How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/abinashajay25-glitch/ml_prediction_system.git
   cd ml_prediction_system
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. *(Optional — trained model is already included)* Retrain and regenerate all charts:
   ```bash
   python train_model.py
   ```
4. Launch the **SmartHome AI** Streamlit dashboard:
   ```bash
   streamlit run app.py
   ```

## Streamlit Community Cloud Deployment

1. Visit [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **New app** and select:
   - **Repository:** `abinashajay25-glitch/ml_prediction_system`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. Click **Deploy!** Streamlit installs `requirements.txt` and loads `models/house_price_model.pkl` automatically.

## Future Enhancements

- Compare Linear Regression against regularized models (Ridge/Lasso) and tree ensembles (Random Forest, Gradient Boosting / XGBoost).
- Explore log-transformed target modeling (`log1p(price)`) to reduce luxury-property heteroscedasticity.
- Add interactive Folium/Plotly map views using `lat`/`long` coordinates from `data/housing.csv`.
- Add prediction confidence intervals and batch CSV valuation uploads.

## Author

Built as a **B.Tech AI & Data Science Internship Portfolio Project**.
