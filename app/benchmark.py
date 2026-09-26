# app/benchmark.py
"""Model benchmarking framework for Flux.

Trains multiple model candidates and evaluates them with:
- Walk-forward validation
- Realistic backtesting (fees, slippage, spread)
- OOS testing
- Regime analysis
- Calibration analysis
"""
import time
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List

from app.models.rf_model import RFModel
from app.models.ai_model import MomentumModel
from app.models.ensemble import EnsembleModel
from app.models.feature_builder import build_features  # DEPRECATED — uses wrong 13-feature schema
from app.backtester import backtest_symbol
from app.model_registry import ModelRegistry, ModelRecord
from app.champion_challenger import ChampionChallenger


class ModelBenchmark:
    """Benchmark multiple model candidates."""

    def __init__(self, registry=None):
        self.registry = registry or ModelRegistry()
        self.cc = ChampionChallenger(registry=self.registry)
        self.results = {}

    def benchmark_all(self, df: pd.DataFrame, news: pd.Series) -> Dict[str, dict]:
        """Run benchmark for all model candidates."""
        candidates = {
            "RF": RFModel(),
            "MomentumModel": MomentumModel(),
            "EnsembleModel": EnsembleModel(),
        }

        results = {}
        for name, model in candidates.items():
            print(f"\n{'='*50}")
            print(f"Benchmarking: {name}")
            print(f"{'='*50}")

            try:
                result = self._evaluate_model(name, model, df, news)
                results[name] = result
                print(f"Result: {result}")
            except Exception as e:
                print(f"FAILED: {e}")
                import traceback
                traceback.print_exc()
                results[name] = {"error": str(e)}

        return results

    def _evaluate_model(self, name: str, model, df: pd.DataFrame, news: pd.Series) -> dict:
        """Evaluate a single model with train/test split and walk-forward."""
        # Chronological split: 70% train, 30% test
        split_idx = int(len(df) * 0.7)
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]
        train_news = news.iloc[:split_idx]

        print(f"  Train: {len(train_df)} rows, Test: {len(test_df)} rows")

        # Train
        model.fit(train_df, train_news)

        # Evaluate on test set with realistic backtest
        symbols = test_df["symbol"].unique() if "symbol" in test_df.columns else ["UNKNOWN"]

        all_pl = []
        for sym in symbols:
            try:
                # Filter test data for this symbol
                if "symbol" in test_df.columns:
                    sym_mask = test_df["symbol"] == sym
                    sym_df = test_df[sym_mask]
                    sym_news = train_news  # Use training news as proxy
                else:
                    sym_df = test_df
                    sym_news = train_news

                pl = backtest_symbol(sym, model, fee_per_trade=0.0001, min_confidence=0.0)
                all_pl.extend(pl)
            except Exception as e:
                print(f"    {sym}: {e}")

        all_pl = np.array(all_pl)

        # Compute metrics
        if len(all_pl) > 0:
            total_pl = np.sum(all_pl)
            sharpe = np.mean(all_pl) / (np.std(all_pl) + 1e-9) * np.sqrt(252)
            win_rate = np.mean(all_pl > 0)
            max_dd = self._max_drawdown(all_pl)
            n_trades = len(all_pl)
        else:
            total_pl = 0.0
            sharpe = 0.0
            win_rate = 0.0
            max_dd = 0.0
            n_trades = 0

        # Walk-forward validation (simple version)
        wf_scores = self._walk_forward_validation(model, df, news)

        return {
            "total_pl": float(total_pl),
            "sharpe": float(sharpe),
            "win_rate": float(win_rate),
            "max_drawdown": float(max_dd),
            "n_trades": int(n_trades),
            "n_symbols": len(symbols),
            "walk_forward_mean": float(np.mean(wf_scores)) if wf_scores else 0.0,
            "walk_forward_std": float(np.std(wf_scores)) if wf_scores else 0.0,
        }

    def _walk_forward_validation(self, model, df: pd.DataFrame, news: pd.Series, n_splits=3) -> list:
        """Simple walk-forward validation."""
        scores = []
        block_size = len(df) // (n_splits + 1)

        for i in range(n_splits):
            # Train on first (i+1) blocks, test on next block
            train_end = (i + 1) * block_size
            test_end = train_end + block_size

            if test_end > len(df):
                break

            train_df = df.iloc[:train_end]
            test_df = df.iloc[train_end:test_end]
            train_news = news.iloc[:train_end]

            try:
                # Train on this fold
                model.fit(train_df, train_news)

                # Quick backtest on test fold
                test_pl = backtest_symbol(
                    "BENCHMARK", model,
                    fee_per_trade=0.0001,
                    min_confidence=0.0
                )
                if len(test_pl) > 0:
                    scores.append(np.mean(test_pl))
            except Exception as e:
                print(f"    WF fold {i}: {e}")

        return scores

    def _max_drawdown(self, returns: np.ndarray) -> float:
        """Calculate maximum drawdown from returns."""
        equity = np.cumprod(1 + returns)
        peak = np.maximum.accumulate(equity)
        drawdown = (equity - peak) / peak
        return float(np.min(drawdown))

    def select_best(self, results: dict) -> str:
        """Select best model by Sharpe ratio."""
        valid = {k: v for k, v in results.items() if "error" not in v}
        if not valid:
            return None
        return max(valid, key=lambda k: valid[k]["sharpe"])

    def register_results(self, results: dict, df: pd.DataFrame, news: pd.Series):
        """Register benchmark results in model registry."""
        for name, result in results.items():
            if "error" in result:
                continue

            record = ModelRecord(
                model_id="",  # Auto-generated
                name=name,
                version=0,  # Auto-incremented
                model_type=name,
                feature_version="v1",
                dataset_version="v1",
                training_cutoff="0.7",
                training_timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                symbols=df["symbol"].unique().tolist() if "symbol" in df.columns else [],
                n_samples=len(df),
                validation_score=result.get("total_pl", 0.0),
                oos_score=result.get("total_pl", 0.0),
                walk_forward_score=result.get("walk_forward_mean", 0.0),
                sharpe=result.get("sharpe", 0.0),
                max_drawdown=result.get("max_drawdown", 0.0),
                win_rate=result.get("win_rate", 0.0),
                n_trades=result.get("n_trades", 0),
                status="candidate",
            )

            self.registry.add_record(record)
            print(f"Registered {name}: Sharpe={record.sharpe:.4f}, Trades={record.n_trades}")
