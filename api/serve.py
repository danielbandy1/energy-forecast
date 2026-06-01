#!/usr/bin/env python3
"""
FastAPI inference endpoint — AEP hourly energy demand forecasting.

Run:
    uvicorn api.serve:app --host 0.0.0.0 --port 8002

POST /forecast/window  — forecast next N hours given recent readings as context
POST /forecast/batch   — score a pre-built feature matrix directly (advanced)
GET  /health
"""
from __future__ import annotations
import json
import pathlib
import sys
from contextlib import asynccontextmanager

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import numpy as np
import lightgbm as lgb
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features import FEATURE_COLS, TARGET, build_features

MODEL_PATH   = pathlib.Path(__file__).parent.parent / "models" / "lgbm_energy.txt"
RESULTS_PATH = pathlib.Path(__file__).parent.parent / "models" / "results.json"

_model: lgb.Booster | None = None
_results: dict = {}


def _load():
    global _model, _results
    if _model is None:
        _model = lgb.Booster(model_file=str(MODEL_PATH))
        if RESULTS_PATH.exists():
            with open(RESULTS_PATH) as f:
                _results = json.load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load()
    yield


app = FastAPI(
    title="Energy Demand Forecast API",
    description=(
        "Short-term load forecasting for AEP (PJM Interconnection) using LightGBM. "
        "Pass recent hourly readings via /forecast/window to get predictions. "
        "Minimum 720 readings (30 days) needed for full lag coverage."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class HourlyReading(BaseModel):
    datetime: str  = Field(..., example="2018-01-15 14:00:00",
                           description="ISO datetime string (hourly)")
    mw: float      = Field(..., gt=0, description="Actual MW demand at this hour")


class ForecastPoint(BaseModel):
    datetime: str
    forecast_mw: float
    hour: int
    dayofweek: int


class ForecastResponse(BaseModel):
    forecasts: list[ForecastPoint]
    horizon_hours: int
    model_test_mape_pct: float
    model_test_rmse_mw: float
    lag_coverage: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "test_mape_pct": _results.get("mape_pct"),
        "test_rmse_mw":  _results.get("rmse_mw"),
    }


@app.post("/forecast/window", response_model=ForecastResponse)
def forecast_window(readings: list[HourlyReading], horizon: int = 24):
    """
    Forecast the next `horizon` hours (default 24) using the provided recent readings
    as lag context. Pass at least 720 readings (30 days) for full feature coverage;
    168 readings (1 week) gives partial coverage with slightly reduced accuracy.
    """
    _load()
    if len(readings) < 24:
        raise HTTPException(400, "Need at least 24 hourly readings for lag_24h coverage.")
    if horizon < 1 or horizon > 168:
        raise HTTPException(400, "horizon must be 1–168 hours.")

    rows = [{"Datetime": r.datetime, TARGET: r.mw} for r in readings]
    df_hist = pd.DataFrame(rows)

    # Build synthetic future rows — datetime only, MW will be NaN (lag features from history)
    last_dt = pd.to_datetime(df_hist["Datetime"].iloc[-1])
    future_rows = [{"Datetime": (last_dt + pd.Timedelta(hours=i+1)).isoformat(),
                    TARGET: np.nan}
                   for i in range(horizon)]
    df_all = pd.concat([df_hist, pd.DataFrame(future_rows)], ignore_index=True)

    try:
        df_feat = build_features(df_all)
    except Exception as e:
        raise HTTPException(422, f"Feature build error: {e}")

    future_feat = df_feat.iloc[-horizon:]
    X = future_feat[FEATURE_COLS]

    missing_cols = X.columns[X.isna().any()].tolist()
    lag_coverage = "full" if not missing_cols else f"partial (missing lag in: {missing_cols[:3]})"

    if X.isna().all(axis=1).any():
        raise HTTPException(422, "Too few readings — cannot build any features for forecast horizon.")

    X_filled = X.fillna(X.median())
    preds = _model.predict(X_filled)

    forecasts = []
    for i, (_, row) in enumerate(future_feat.iterrows()):
        forecasts.append(ForecastPoint(
            datetime=str(row["Datetime"]),
            forecast_mw=round(float(preds[i]), 1),
            hour=int(row["hour"]),
            dayofweek=int(row["dayofweek"]),
        ))

    return ForecastResponse(
        forecasts=forecasts,
        horizon_hours=horizon,
        model_test_mape_pct=_results.get("mape_pct", 0.0),
        model_test_rmse_mw=_results.get("rmse_mw", 0.0),
        lag_coverage=lag_coverage,
    )
