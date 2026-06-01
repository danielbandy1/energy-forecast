#!/usr/bin/env python3
"""
Train LightGBM energy demand forecaster on AEP hourly PJM data.

Split: train 2004–2016 | val 2017 | test 2018
Tune:  Optuna minimising val MAPE (50 trials, LightGBM early stopping)
Save:  models/lgbm_energy.txt  +  models/results.json
"""
from __future__ import annotations
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.features import FEATURE_COLS, TARGET, build_features

DATA_PATH    = pathlib.Path(__file__).parent.parent / "data/raw/AEP_hourly.csv"
MODEL_DIR    = pathlib.Path(__file__).parent.parent / "models"
MODEL_PATH   = MODEL_DIR / "lgbm_energy.txt"
RESULTS_PATH = MODEL_DIR / "results.json"

WARMUP = 720   # hours of lag needed before first usable row (720 = 30 days)
N_TRIALS = 50


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def load_split():
    df = pd.read_csv(DATA_PATH)
    df = build_features(df).dropna(subset=FEATURE_COLS).reset_index(drop=True)

    train_mask = df["year"] <= 2016
    val_mask   = df["year"] == 2017
    test_mask  = df["year"] == 2018

    X_train, y_train = df.loc[train_mask, FEATURE_COLS], df.loc[train_mask, TARGET]
    X_val,   y_val   = df.loc[val_mask,   FEATURE_COLS], df.loc[val_mask,   TARGET]
    X_test,  y_test  = df.loc[test_mask,  FEATURE_COLS], df.loc[test_mask,  TARGET]
    return X_train, y_train, X_val, y_val, X_test, y_test, df


def objective(trial, X_train, y_train, X_val, y_val):
    params = {
        "objective":        "regression",
        "metric":           "mape",
        "verbosity":        -1,
        "boosting_type":    "gbdt",
        "num_leaves":       trial.suggest_int("num_leaves", 20, 300),
        "max_depth":        trial.suggest_int("max_depth", 3, 12),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "min_child_samples":trial.suggest_int("min_child_samples", 10, 100),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "n_jobs":           -1,
        "seed":             42,
    }
    dtrain = lgb.Dataset(X_train, y_train)
    dval   = lgb.Dataset(X_val,   y_val, reference=dtrain)
    cb = lgb.early_stopping(50, verbose=False)
    model = lgb.train(
        params, dtrain,
        num_boost_round=2000,
        valid_sets=[dval],
        callbacks=[cb, lgb.log_evaluation(-1)],
    )
    trial.set_user_attr("best_iteration", model.best_iteration)
    pred = model.predict(X_val)
    return mape(y_val.values, pred)


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    print("Loading and splitting data...")
    X_train, y_train, X_val, y_val, X_test, y_test, df = load_split()
    print(f"  train={len(X_train):,}  val={len(X_val):,}  test={len(X_test):,}")

    print(f"\nRunning Optuna ({N_TRIALS} trials)...")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42),
                                pruner=optuna.pruners.MedianPruner(n_warmup_steps=10))
    study.optimize(lambda t: objective(t, X_train, y_train, X_val, y_val),
                   n_trials=N_TRIALS, show_progress_bar=True)

    best = study.best_params
    print(f"\nBest val MAPE: {study.best_value:.4f}%")
    print(f"Best params: {best}")

    print("\nRetraining on train+val with best params...")
    X_tv = pd.concat([X_train, X_val])
    y_tv = pd.concat([y_train, y_val])
    final_params = {
        "objective":        "regression",
        "metric":           "mape",
        "verbosity":        -1,
        "boosting_type":    "gbdt",
        "n_jobs":           -1,
        "seed":             42,
        **best,
    }
    last_step = study.best_trial.user_attrs.get("best_iteration")
    n_rounds = int(last_step * 1.1) if last_step else 1000
    model = lgb.train(final_params, lgb.Dataset(X_tv, y_tv),
                      num_boost_round=max(n_rounds, 300),
                      callbacks=[lgb.log_evaluation(100)])
    model.save_model(str(MODEL_PATH))
    print(f"Model saved → {MODEL_PATH}")

    pred_test = model.predict(X_test)
    test_mape = mape(y_test.values, pred_test)
    test_rmse = float(np.sqrt(mean_squared_error(y_test, pred_test)))
    test_mae  = float(mean_absolute_error(y_test, pred_test))
    print(f"\nTest  MAPE: {test_mape:.4f}%")
    print(f"Test  RMSE: {test_rmse:.1f} MW")
    print(f"Test  MAE:  {test_mae:.1f} MW")

    results = {
        "mape_pct":  round(test_mape, 4),
        "rmse_mw":   round(test_rmse, 1),
        "mae_mw":    round(test_mae, 1),
        "val_mape":  round(study.best_value, 4),
        "n_rounds":  n_rounds,
        "best_params": best,
        "train_rows": len(X_train),
        "val_rows":   len(X_val),
        "test_rows":  len(X_test),
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved → {RESULTS_PATH}")

    pred_df = pd.DataFrame({
        "Datetime": df.loc[df["year"] == 2018, "Datetime"].values,
        "actual_mw": y_test.values,
        "pred_mw": pred_test,
    })
    pred_df.to_csv(MODEL_DIR / "test_predictions.csv", index=False)
    print("Test predictions saved → models/test_predictions.csv")


if __name__ == "__main__":
    main()
