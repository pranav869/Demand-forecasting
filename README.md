# Demand-forecasting

Walmart M5 demand forecasting pipeline (Steps 1–7 implemented).

## Setup

Place raw M5 CSV files in `public/` (`sales_train_validation.csv`, `calendar.csv`, `sell_prices.csv`) and configure subset/paths in `config.yaml`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Pipeline

```bash
python -m src.data.inspect_raw
python -m src.data.load
python -m src.data.clean
python -m src.segmentation
python -m src.models.baselines
python -m src.models.croston
python -m src.models.sarima
python -m src.models.prophet_model
python -m src.models.gbm
python -m src.models.lstm
python -m src.models.hybrid
python -m src.evaluation.run_eval
pytest -v
```

Multi-horizon ML/DL/hybrid models use **recursive multi-step rollout** (`models.multi_horizon_strategy: recursive` in `config.yaml`), feeding step-by-step predictions into the causal lag and rolling feature buffers.

Notebooks: `notebooks/01_eda.ipynb`, `notebooks/02_segmentation.ipynb`.
