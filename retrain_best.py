#!/usr/bin/env python3
"""
Retrain final model using best params found by MCC Optuna run.
Best val MAPE: 0.6985% (trial 49/50, MCC job 35217418)
"""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.features import FEATURE_COLS, TARGET, build_features
from src.train import load_split, mape

MODEL_DIR  = pathlib.Path("models")
MODEL_PATH = MODEL_DIR / "lgbm_energy.txt"
RESULTS_PATH = MODEL_DIR / "results.json"

BEST_PARAMS = {
    "num_leaves":        67,
    "max_depth":         12,
    "learning_rate":     0.03555714650661428,
    "min_child_samples": 38,
    "subsample":         0.9036660997609469,
    "colsample_bytree":  0.8750380770311709,
    "reg_alpha":         0.9189565004780675,
    "reg_lambda":        0.00151911926697692,
}
VAL_MAPE = 0.6985

MODEL_DIR.mkdir(exist_ok=True)
print("Loading data...")
X_train, y_train, X_val, y_val, X_test, y_test, df = load_split()

X_tv = pd.concat([X_train, X_val])
y_tv = pd.concat([y_train, y_val])

params = {
    "objective": "regression", "metric": "mape",
    "verbosity": -1, "boosting_type": "gbdt",
    "n_jobs": -1, "seed": 42,
    **BEST_PARAMS,
}

print("Retraining with early stopping on val set (held out from final model)...")
dtrain = lgb.Dataset(X_train, y_train)
dval   = lgb.Dataset(X_val, y_val, reference=dtrain)
probe  = lgb.train(params, dtrain, num_boost_round=2000,
                   valid_sets=[dval],
                   callbacks=[lgb.early_stopping(50, verbose=False),
                               lgb.log_evaluation(100)])
n_rounds = int(probe.best_iteration * 1.1)
print(f"Early stopping at {probe.best_iteration} → final rounds: {n_rounds}")

print("Final retrain on train+val...")
model = lgb.train(params, lgb.Dataset(X_tv, y_tv),
                  num_boost_round=n_rounds,
                  callbacks=[lgb.log_evaluation(100)])
model.save_model(str(MODEL_PATH))
print(f"Model saved → {MODEL_PATH}")

pred_test = model.predict(X_test)
test_mape = mape(y_test.values, pred_test)
test_rmse = float(np.sqrt(mean_squared_error(y_test, pred_test)))
test_mae  = float(mean_absolute_error(y_test, pred_test))
print(f"\nTest MAPE: {test_mape:.4f}%  RMSE: {test_rmse:.1f} MW  MAE: {test_mae:.1f} MW")

results = {
    "mape_pct": round(test_mape, 4), "rmse_mw": round(test_rmse, 1),
    "mae_mw": round(test_mae, 1), "val_mape": VAL_MAPE,
    "n_rounds": n_rounds, "best_params": BEST_PARAMS,
    "train_rows": len(X_train), "val_rows": len(X_val), "test_rows": len(X_test),
}
with open(RESULTS_PATH, "w") as f:
    json.dump(results, f, indent=2)
print(f"Results saved → {RESULTS_PATH}")

pred_df = pd.DataFrame({
    "Datetime": df.loc[df["year"] == 2018, "Datetime"].values,
    "actual_mw": y_test.values, "pred_mw": pred_test,
})
pred_df.to_csv(MODEL_DIR / "test_predictions.csv", index=False)
print("Predictions saved → models/test_predictions.csv")
