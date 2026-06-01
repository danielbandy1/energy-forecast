from __future__ import annotations
import numpy as np
import pandas as pd

FEATURE_COLS = [
    "hour", "dayofweek", "month", "quarter", "year", "dayofyear", "weekofyear",
    "is_weekend",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    "lag_1h", "lag_24h", "lag_168h", "lag_336h",
    "rolling_mean_24h", "rolling_std_24h", "rolling_mean_168h", "rolling_mean_720h",
    "lag_diff_24h", "lag_diff_168h",
]

TARGET = "AEP_MW"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)

    df["hour"]       = df["Datetime"].dt.hour
    df["dayofweek"]  = df["Datetime"].dt.dayofweek
    df["month"]      = df["Datetime"].dt.month
    df["quarter"]    = df["Datetime"].dt.quarter
    df["year"]       = df["Datetime"].dt.year
    df["dayofyear"]  = df["Datetime"].dt.dayofyear
    df["weekofyear"] = df["Datetime"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    # Cyclical encoding — prevents discontinuities at hour 23→0, Dec→Jan, etc.
    df["hour_sin"]  = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"]  = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"]   = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"]   = np.cos(2 * np.pi * df["dayofweek"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    mw = df[TARGET]
    df["lag_1h"]   = mw.shift(1)
    df["lag_24h"]  = mw.shift(24)
    df["lag_168h"] = mw.shift(168)
    df["lag_336h"] = mw.shift(336)

    shifted = mw.shift(1)
    df["rolling_mean_24h"]  = shifted.rolling(24).mean()
    df["rolling_std_24h"]   = shifted.rolling(24).std()
    df["rolling_mean_168h"] = shifted.rolling(168).mean()
    df["rolling_mean_720h"] = shifted.rolling(720).mean()

    df["lag_diff_24h"]  = df["lag_1h"] - df["lag_24h"]
    df["lag_diff_168h"] = df["lag_1h"] - df["lag_168h"]

    return df
