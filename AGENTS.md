# Demand Forecasting for Supply Chain (M5 Dataset)

> Project brief and agent instructions. Read this fully before writing code. Build the **core pipeline first**, then add optional extensions.

## 1. Goal

Build a demand forecasting system on the **M5 Forecasting – Accuracy** (Walmart) dataset that:

1. Cleans and explores the data.
2. Segments product-store series by demand pattern (smooth / erratic / intermittent / lumpy).
3. Trains and compares baselines, statistical, ML, DL and hybrid models.
4. Evaluates them on the same time-based validation window at 7-, 14- and 28-day horizons.
5. Serves forecasts, prediction intervals and a reorder suggestion in a **Streamlit** dashboard.
6. Runs inside **Docker**.

This is a planning aid on historical data, not a live retail system and not a full inventory optimiser.

## 2. Tech Stack

| Area | Tools |
| --- | --- |
| Language | Python 3.10+ |
| Data | pandas, numpy, pyarrow (parquet for processed data) |
| Viz | matplotlib, plotly |
| Statistical | statsmodels (SES/DES/TES, SARIMA), prophet |
| Intermittent | Croston / TSB (implement manually or use `statsforecast`) |
| ML | scikit-learn, LightGBM (preferred) or XGBoost |
| DL | TensorFlow / Keras (LSTM, small MLP) |
| App | Streamlit |
| Packaging | Docker |
| Dev | Jupyter, VS Code/Antigravity, Git |

Pin all versions in `requirements.txt`.

## 3. Dataset

Source: https://www.kaggle.com/competitions/m5-forecasting-accuracy/data

Files used (place in `data/raw/`, never modify them):

- `sales_train_validation.csv` – daily sales per product-store (wide format, `d_1 ... d_1913`)
- `calendar.csv` – dates, weekday, events, SNAP flags
- `sell_prices.csv` – weekly price per store-item

**Use a manageable subset first** (e.g. 1 to 3 stores, or a sample of items across categories). Make the subset configurable in one place (`config.yaml`) so it can be expanded later.

Default forecast horizon: **28 days**. Also report 7 and 14 days.

## 4. Repository Structure

```
.
├── AGENTS.md
├── README.md
├── config.yaml                # subset selection, horizons, split dates, paths
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore                 # ignore data/raw, data/processed, models/
├── data/
│   ├── raw/                   # untouched Kaggle files
│   └── processed/             # parquet outputs
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_segmentation.ipynb
├── src/
│   ├── data/
│   │   ├── load.py            # read + melt wide sales to long
│   │   ├── clean.py           # stockout handling, outlier capping
│   │   └── features.py        # lags, rolling stats, calendar, price features
│   ├── segmentation.py        # ADI / CV² classification
│   ├── models/
│   │   ├── baselines.py       # naive, seasonal naive, moving avg, SES/DES/TES
│   │   ├── sarima.py
│   │   ├── prophet_model.py
│   │   ├── croston.py         # Croston + TSB
│   │   ├── gbm.py             # LightGBM/XGBoost
│   │   ├── lstm.py            # LSTM + small MLP
│   │   └── hybrid.py          # base forecast + residual GBM/RF
│   ├── evaluation/
│   │   ├── metrics.py         # MAE, RMSE, WAPE, MASE, (WRMSSE optional)
│   │   └── run_eval.py        # same split, by segment and horizon
│   ├── intervals.py           # prediction intervals
│   └── inventory.py           # safety stock + reorder point
├── app/
│   └── streamlit_app.py
├── models/                    # saved models + preprocessing artifacts
├── results/                   # metrics tables (csv/parquet) used by the app
└── tests/
```

## 5. Implementation Plan (in order)

Complete each step and its acceptance check before moving on.

### Step 1 – Load data
- Read the three CSVs; inspect columns, date range, item/store IDs.
- Melt sales from wide to long (`id, item_id, store_id, d, sales`), join `calendar` and `sell_prices`.
- Downcast dtypes to save memory; save to `data/processed/*.parquet`.
- **Done when:** a single merged long-format parquet exists for the configured subset.

### Step 2 – Clean
- Detect **long runs of zero sales that look like stockouts** (e.g. zeros before an item's first sale, or unusually long zero streaks for an otherwise active item) and treat them as **missing demand**, not true zero. Make the run-length threshold configurable.
- Cap extreme outliers (e.g. winsorise per series at a high percentile or IQR-based bound).
- Keep a flag column for imputed/capped rows.
- **Done when:** cleaning is a reproducible function and logs how many rows were affected.

### Step 3 – EDA (notebook)
- Daily and weekly sales plots; compare stores and categories.
- Weekly seasonality, monthly trend, zero-sales periods.
- Effect of events, holidays, **SNAP days** and price changes.
- **Done when:** `01_eda.ipynb` runs top to bottom with commentary.

### Step 4 – Demand segmentation
- For each product-store series compute **ADI** (average demand interval) and **CV²** (squared coefficient of variation of non-zero demand).
- Classify with the standard thresholds: ADI = 1.32, CV² = 0.49.
  - smooth: ADI < 1.32, CV² < 0.49
  - erratic: ADI < 1.32, CV² ≥ 0.49
  - intermittent: ADI ≥ 1.32, CV² < 0.49
  - lumpy: ADI ≥ 1.32, CV² ≥ 0.49
- Save `results/segments.parquet`.
- **Done when:** every series in the subset has a segment label and a count per segment is printed.

### Step 5 – Baselines
- Naive, **seasonal naive** (same weekday last week), moving average, SES / DES / TES.
- These are the reference every advanced model must beat.

### Step 6 – Models
- **SARIMA** (statsmodels) and **Prophet**: per-series, on a selected set of series.
- **Croston / TSB**: for intermittent and lumpy series.
- **Gradient Boosting** (LightGBM/XGBoost): global model across series using item/store identifiers plus features:
  - lags (1, 7, 14, 28), rolling mean/std (7, 14, 28), weekday, month
  - event flags, **SNAP flag**, holiday flag, **days-to-next-event**
  - price, price change vs previous week
- **LSTM** and a small **MLP**: sequence input, trained on a smaller subset; keep training time bounded.
- **Hybrid**: take the best base forecast, train GBM or Random Forest on its **residuals**, final = base + predicted residual.
- Use **recursive or direct multi-horizon** forecasting consistently and document the choice.

### Step 7 – Evaluation
- **Time-based split only.** Train on earlier dates, validate on later dates. **Never shuffle** time-series data. No future information in features (watch rolling features and target leakage).
- All models use **identical** train/validation dates.
- Metrics: **MAE, RMSE, WAPE, MASE**. Use MASE (not MAPE) because of zero-sales days. WRMSSE is optional if time permits.
- Report results **per demand segment** and **per horizon (7, 14, 28 days)**.
- Also compute bias (over- vs under-forecast) per model/horizon.
- Output to `results/metrics.parquet` (columns: model, segment, horizon, metric, value).
- **Done when:** one command regenerates the full comparison table.

### Step 8 – Select and save
- Pick the best model overall and the best model per segment.
- Save trained models and all preprocessing info (encoders, feature lists, config) to `models/`.
- Save forecasts for the validation window and future 28 days to `results/`.

### Step 9 – Prediction intervals and reorder logic
- Prediction intervals: quantile regression (LightGBM quantile objective), model-native intervals (SARIMA/Prophet), or empirical residual quantiles. Pick one approach per model and document it.
- `inventory.py`:
  - lead-time demand = sum of forecast over the selected lead time (days)
  - safety stock = z × forecast error std (or derived from the interval width) scaled to lead time
  - reorder point = lead-time demand + safety stock
  - compare with user-entered current stock and return a simple "reorder now / OK" message
- Keep it a simple planning aid.

### Step 10 – Streamlit dashboard (`app/streamlit_app.py`)
Features:
- Select store and product (or category, depending on subset).
- Historical daily sales line chart (plotly).
- Next 28 days forecast with **prediction interval band**.
- Model selector and comparison of predictions.
- Evaluation scores table: MAE, RMSE, WAPE, MASE.
- Show the item's **demand pattern** and the **best model for that pattern**.
- Error by horizon (7/14/28) and over/under-forecast tendency.
- Reorder panel: lead time input, service level input, current stock input, resulting reorder point and suggestion.
- The app must **load precomputed results and saved models**. It must not retrain on page load. Use `st.cache_data` / `st.cache_resource`.

### Step 11 – Docker
- `Dockerfile`: slim Python base, install `requirements.txt`, copy `app/`, `src/`, `models/`, `results/`, expose 8501, run `streamlit run app/streamlit_app.py --server.address=0.0.0.0`.
- Do not bake raw Kaggle data into the image; mount `data/` as a volume if needed.
- **Done when:** `docker build` and `docker run -p 8501:8501` start the dashboard.

## 6. Priorities and Scope Control

1. **Must have (core pipeline):** load, clean, EDA, baselines, SARIMA, Prophet, LightGBM, evaluation, dashboard, Docker.
2. **Should have:** Croston/TSB, prediction intervals, reorder suggestion.
3. **Optional extensions (only after core works):** segmentation-wise reporting polish, hybrid model, horizon analysis, LSTM/MLP, WRMSSE.

Goal of v1: a **complete working end-to-end pipeline** on a small subset, not every model on the full dataset.

## 7. Coding Conventions

- Python, type hints, short docstrings, `black`-style formatting.
- Config in `config.yaml`; no hard-coded paths or magic numbers.
- Set random seeds everywhere for reproducibility.
- Separate raw, processed and result data. Never edit raw data.
- Keep functions pure and testable; heavy work in `src/`, notebooks only for exploration.
- Add small unit tests for: metrics (MASE, WAPE), ADI/CV² classification, Croston/TSB, safety-stock math, and a leakage check on features.
- Use `logging` instead of `print` in `src/`.
- Commit in small steps with clear messages.

## 8. Known Limitations (keep in mind)

- Full M5 is large: use a subset, parquet and downcasting to control memory.
- LSTM is slow without GPU: cap epochs, use a small subset, add early stopping.
- Many zero-sales days make forecasting hard: this is why MASE, Croston/TSB and segmentation exist.
- Results describe historical Walmart data, not a live store.

## 9. Definition of Done

- [ ] `config.yaml` drives subset, split and horizons
- [ ] Cleaning handles stockout runs and outliers
- [ ] EDA notebook and segmentation results exist
- [ ] Baselines, SARIMA, Prophet, GBM (plus Croston/TSB) evaluated on identical splits
- [ ] Metrics reported by model × segment × horizon
- [ ] Best model saved with preprocessing artifacts
- [ ] Dashboard shows history, 28-day forecast with intervals, metrics, segment info and reorder panel
- [ ] Docker image builds and the app runs in a container
- [ ] README with setup, run and Docker instructions

## 10. References

1. M5 Forecasting – Accuracy data: https://www.kaggle.com/competitions/m5-forecasting-accuracy/data
2. M5 competition overview: https://www.kaggle.com/competitions/m5-forecasting-accuracy
3. Vikas et al. (2021), *A Comprehensive Study on Demand Forecasting Methods and Algorithms for Retail Industries*, JUSST 23(6), 409–420.
4. Kochak and Sharma (2015), *Demand Forecasting Using Neural Network for Supply Chain Management*, IJMERR 4(1), 96–104.
