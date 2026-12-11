# Demand-forecasting

Walmart M5 demand forecasting pipeline (Steps 1–4 implemented).

## Setup

Place raw M5 CSV files in `public/` (`sales_train_validation.csv`, `calendar.csv`, `sell_prices.csv`) and configure subset/paths in `config.yaml`.

```bash
pip install -r requirements.txt
```

## Run Pipeline (Steps 1–4)

```bash
python -m src.data.inspect_raw
python -m src.data.load
python -m src.data.clean
python -m src.models.baselines
pytest -v
```

EDA notebook: `notebooks/01_eda.ipynb`.
