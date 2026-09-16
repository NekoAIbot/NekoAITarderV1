#!/usr/bin/env python3
# scripts/tune_xgb.py
"""XGBoost hyperparameter tuning for Flux.

Uses Optuna with realistic backtests (fees + slippage).
"""
import sys
from pathlib import Path
import optuna

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import FOREX_MAJORS
from app.backtester import backtest_symbol
from app.models.xgb_model import MomentumModel
import numpy as np


def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
    }

    model = MomentumModel(**params)

    # Quick backtest on two symbols
    syms = FOREX_MAJORS[:2]
    pl_total = 0.0
    ntrades = 0
    for s in syms:
        pl = backtest_symbol(s, model, fee_per_trade=0.0001)
        pl_total += np.nansum(pl)
        ntrades += len(pl)

    return pl_total / max(1, ntrades)


if __name__ == "__main__":
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20)
    print("Best params:", study.best_params)
    print("Best value:", study.best_value)
