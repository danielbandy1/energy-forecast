# Energy Demand Forecasting

[![Tests](https://img.shields.io/badge/tests-passing-brightgreen)](#)
[![MAPE](https://img.shields.io/badge/test%20MAPE-0.71%25-blue)](#quick-results)
[![RMSE](https://img.shields.io/badge/RMSE-144.6%20MW-green)](#quick-results)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://python.org)
[![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-ff4b4b)](https://streamlit.io)
[![License](https://img.shields.io/badge/license-MIT-lightgrey)](#license)

End-to-end electricity demand forecasting pipeline on the AEP hourly PJM dataset: time-series feature engineering, Optuna-tuned LightGBM, held-out 2018 evaluation, and a FastAPI + Streamlit serving stack.

**Result callout:** Optuna-tuned LightGBM achieves **0.71% MAPE** and **144.6 MW RMSE** on the fully held-out 2018 test year.

**Dataset:** [AEP Hourly Energy Consumption — PJM](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) — 14 years of hourly demand readings (2004–2018) from the AEP region of the PJM Interconnection.

---

## Quick Results

Trained on 2004–2016, validated on 2017, tested on 2018 (fully held-out). Optuna-tuned LightGBM achieves **0.71% MAPE** on the test year — beating typical industry baselines of 1–3% for day-ahead load forecasting.

| Metric | Value |
|---|---|
| Test MAPE | **0.71%** |
| Test RMSE | 144.6 MW |
| Test MAE | 108.3 MW |
| Val MAPE (Optuna best) | 0.70% |
| Training rows | 106,657 |
| Optuna trials | 50 |
| Boosting rounds | 2,200 |

---

## Architecture

```
data/raw/AEP_hourly.csv
        │
        ▼
src/features.py          ← lag features, calendar encoding, rolling stats
        │
        ▼
src/train.py             ← Optuna (50 trials) → LightGBM → models/
        │
        ├── api/serve.py ← FastAPI /predict endpoint
        └── app.py       ← Streamlit dashboard
```

**Feature engineering:** hour-of-day, day-of-week, month, year, is-weekend, lag-24h, lag-168h (weekly), rolling-mean-24h, rolling-std-24h. No external weather data — purely endogenous signal.

**Tuning:** Optuna TPE sampler, MedianPruner, minimising val MAPE. Early stopping (50 rounds patience) per trial. Final model retrained on train+val with best iteration × 1.1 rounds.

---

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Download dataset (Kaggle API required)
kaggle datasets download robikscube/hourly-energy-consumption -d data/raw/

# Train (runs Optuna + saves model to models/)
python -m src.train

# Retrain with saved best params (faster)
python retrain_best.py

# Serve FastAPI
uvicorn api.serve:app --reload

# Launch Streamlit dashboard
streamlit run app.py
```

**API usage:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"datetime": "2018-06-15 14:00:00"}'
```

---

## Project Structure

```
energy-forecast/
├── src/
│   ├── features.py      # Feature engineering pipeline
│   └── train.py         # Optuna tuning + LightGBM training
├── api/
│   └── serve.py         # FastAPI inference endpoint
├── data/raw/            # AEP_hourly.csv (download separately)
├── models/
│   ├── lgbm_energy.txt  # Trained LightGBM model
│   └── results.json     # Metrics + best hyperparameters
├── notebooks/           # EDA and results analysis
├── app.py               # Streamlit dashboard
├── retrain_best.py      # Standalone retrain with saved params
└── requirements.txt
```

---

## License

MIT
