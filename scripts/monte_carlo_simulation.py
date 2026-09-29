#!/usr/bin/env python3
"""Flux Monte Carlo Path Simulation — Phase 6.

Uses validated OOS/holdout trade distribution to simulate account paths.
NOT a prediction — a distribution of possible outcomes.
"""
import numpy as np
from pathlib import Path
import json

# Validated trade distribution from EXP-114/115/116
# Gold trend filter: 470 trades, avg Sharpe 2.41, WR 71.3%
# FX portfolio: 1733 trades, avg Sharpe 1.82, WR ~70%

# Trade-level statistics from validated results
TRADE_STATS = {
    "EURUSD": {
        "win_rate": 0.71,
        "avg_win": 42.31,  # From EXP-093
        "avg_loss": -20.0,  # Estimated from expectancy
        "exp_per_trade": 42.31 * 0.71 + (-20.0) * 0.29,  # ~$24.5
    },
    "XAUUSD": {
        "win_rate": 0.713,
        "avg_win": 387.28,  # From EXP-115 holdout
        "avg_loss": -150.0,  # Estimated
        "exp_per_trade": 387.28 * 0.713 + (-150.0) * 0.287,  # ~$233
    },
}

# More conservative: use actual holdout trade distribution
# EXP-115 Gold holdout: 165 trades, $63,901 PnL, WR 72.1%
# EXP-097 FX holdout: 210 trades, $6,328 PnL, WR 69%

HOLDOUT_STATS = {
    "EURUSD": {
        "win_rate": 0.69,
        "exp_per_trade": 30.13,  # From EXP-097
        "std_per_trade": 50.0,  # Estimated
    },
    "XAUUSD": {
        "win_rate": 0.721,
        "exp_per_trade": 387.28,  # From EXP-115
        "std_per_trade": 400.0,  # Estimated
    },
}


def simulate_account_path(starting_balance, symbol, n_trades, n_simulations=1000, seed=42):
    """Simulate account paths using validated trade distribution."""
    np.random.seed(seed)
    stats = HOLDOUT_STATS[symbol]
    
    ending_balances = []
    max_drawdowns = []
    n_ruined = 0
    
    for _ in range(n_simulations):
        balance = starting_balance
        peak = balance
        max_dd = 0
        
        for _ in range(n_trades):
            # Generate trade outcome
            if np.random.random() < stats["win_rate"]:
                # Win
                pnl = np.random.normal(stats["exp_per_trade"] * 1.5, stats["std_per_trade"])
            else:
                # Loss
                pnl = -np.random.normal(abs(stats["exp_per_trade"]) * 0.5, stats["std_per_trade"] * 0.5)
            
            balance += pnl
            
            # Track drawdown
            if balance > peak:
                peak = balance
            dd = (peak - balance) / peak
            if dd > max_dd:
                max_dd = dd
            
            # Check ruin
            if balance <= 0:
                n_ruined += 1
                break
        
        ending_balances.append(balance)
        max_drawdowns.append(max_dd)
    
    ending_balances = np.array(ending_balances)
    max_drawdowns = np.array(max_drawdowns)
    
    return {
        "starting_balance": starting_balance,
        "symbol": symbol,
        "n_trades": n_trades,
        "n_simulations": n_simulations,
        "median_ending": float(np.median(ending_balances)),
        "p5_ending": float(np.percentile(ending_balances, 5)),
        "p25_ending": float(np.percentile(ending_balances, 25)),
        "p75_ending": float(np.percentile(ending_balances, 75)),
        "p95_ending": float(np.percentile(ending_balances, 95)),
        "median_max_dd": float(np.median(max_drawdowns)),
        "p95_max_dd": float(np.percentile(max_drawdowns, 95)),
        "prob_severe_dd": float(np.mean(max_drawdowns > 0.5)),
        "prob_ruin": float(n_ruined / n_simulations),
    }


def main():
    print("=" * 70)
    print("Flux Monte Carlo Path Simulation — Phase 6")
    print("=" * 70)
    print("\nWARNING: These are simulations, NOT predictions or guarantees.")
    print("They show the distribution of possible outcomes based on")
    print("validated historical trade statistics.\n")
    
    # Test account sizes
    usd_accounts = [5, 10, 20, 50, 100, 500, 1000]
    n_trades = 100  # Simulate 100 trades
    
    all_results = []
    
    for account in usd_accounts:
        for symbol in ["EURUSD", "XAUUSD"]:
            result = simulate_account_path(account, symbol, n_trades)
            all_results.append(result)
            
            if symbol == "EURUSD":
                print(f"\n${account} account ({n_trades} trades):")
                print(f"  Median ending: ${result['median_ending']:.2f}")
                print(f"  5th percentile: ${result['p5_ending']:.2f}")
                print(f"  95th percentile: ${result['p95_ending']:.2f}")
                print(f"  Median max DD: {result['median_max_dd']*100:.1f}%")
                print(f"  95th percentile max DD: {result['p95_max_dd']*100:.1f}%")
                print(f"  P(severe DD >50%): {result['prob_severe_dd']*100:.1f}%")
                print(f"  P(ruin): {result['prob_ruin']*100:.1f}%")
    
    # Save results
    Path("models/monte_carlo_simulation.json").write_text(json.dumps({
        "test_date": "2026-09-20",
        "n_trades": n_trades,
        "n_simulations": 1000,
        "disclaimer": "SIMULATION ONLY — NOT A PREDICTION OR GUARANTEE",
        "results": all_results,
    }, indent=2))
    print("\nResults saved to models/monte_carlo_simulation.json")
    print("\nDONE")


if __name__ == "__main__":
    main()
