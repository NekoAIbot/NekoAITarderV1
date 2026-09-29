"""
Economic Gate — risk metrics and portfolio construction for validated strategies.

Computes proper risk metrics for the +0.5R/-1R strategy:
- Sharpe ratio (annualized)
- Maximum drawdown
- Calmar ratio
- Profit factor
- Kelly criterion
- Optimal position sizing

This module is the final gate before any strategy can be considered
for Champion promotion.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import json

def compute_risk_metrics(trades, initial_capital=100000, annualization=252):
    """Compute comprehensive risk metrics from a list of trade PnLs."""
    if not trades:
        return {"error": "No trades provided"}

    pnls = np.array(trades)
    n = len(pnls)

    # Basic metrics
    total_pnl = pnls.sum()
    mean_pnl = pnls.mean()
    std_pnl = pnls.std()
    win_rate = (pnls > 0).mean()
    loss_rate = (pnls < 0).mean()

    # Profit factor
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    gross_profit = wins.sum()
    gross_loss = abs(losses.sum())
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    # Sharpe ratio
    sharpe = mean_pnl / std_pnl * np.sqrt(annualization) if std_pnl > 0 else 0

    # Equity curve
    equity = initial_capital + np.cumsum(pnls)
    peak = np.maximum.accumulate(equity)
    drawdown = (peak - equity) / peak
    max_drawdown = drawdown.max()

    # Calmar ratio
    total_return = (equity[-1] - initial_capital) / initial_capital
    calmar = total_return / max_drawdown if max_drawdown > 0 else 0

    # Kelly criterion
    if win_rate > 0 and loss_rate > 0:
        avg_win = wins.mean() if len(wins) > 0 else 0
        avg_loss = abs(losses.mean()) if len(losses) > 0 else 0
        kelly = win_rate - (loss_rate * avg_loss / avg_win) if avg_win > 0 else 0
    else:
        kelly = 0

    # Sortino ratio (downside deviation)
    downside = pnls[pnls < 0]
    downside_std = downside.std() if len(downside) > 0 else 0
    sortino = mean_pnl / downside_std * np.sqrt(annualization) if downside_std > 0 else 0

    # Maximum consecutive wins/losses
    max_consec_wins = 0
    max_consec_losses = 0
    consec_wins = 0
    consec_losses = 0
    for p in pnls:
        if p > 0:
            consec_wins += 1
            consec_losses = 0
            max_consec_wins = max(max_consec_wins, consec_wins)
        elif p < 0:
            consec_losses += 1
            consec_wins = 0
            max_consec_losses = max(max_consec_losses, consec_losses)

    return {
        "n_trades": n,
        "total_pnl": float(total_pnl),
        "mean_pnl": float(mean_pnl),
        "std_pnl": float(std_pnl),
        "win_rate": float(win_rate),
        "loss_rate": float(loss_rate),
        "profit_factor": float(profit_factor),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": float(max_drawdown),
        "calmar": float(calmar),
        "total_return": float(total_return),
        "kelly_criterion": float(kelly),
        "max_consec_wins": int(max_consec_wins),
        "max_consec_losses": int(max_consec_losses),
        "gross_profit": float(gross_profit),
        "gross_loss": float(gross_loss),
        "avg_win": float(wins.mean()) if len(wins) > 0 else 0,
        "avg_loss": float(losses.mean()) if len(losses) > 0 else 0,
    }

def compute_portfolio_risk(trade_lists, initial_capital=100000, correlation_matrix=None):
    """Compute portfolio-level risk metrics for multiple strategies."""
    # trade_lists: dict of {symbol: [pnls]}

    # Compute individual metrics
    individual = {}
    for symbol, trades in trade_lists.items():
        individual[symbol] = compute_risk_metrics(trades, initial_capital)

    # Compute portfolio PnL (equal weight)
    min_len = min(len(t) for t in trade_lists.values())
    portfolio_pnls = np.zeros(min_len)
    for symbol, trades in trade_lists.items():
        portfolio_pnls += np.array(trades[:min_len])

    portfolio = compute_risk_metrics(portfolio_pnls, initial_capital * len(trade_lists))

    # Compute correlation matrix if not provided
    if correlation_matrix is None:
        corr = {}
        for s1 in trade_lists:
            for s2 in trade_lists:
                if s1 != s2:
                    t1 = trade_lists[s1][:min_len]
                    t2 = trade_lists[s2][:min_len]
                    if len(t1) > 1 and len(t2) > 1:
                        corr[f"{s1}_{s2}"] = float(np.corrcoef(t1, t2)[0, 1])

    return {
        "individual": individual,
        "portfolio": portfolio,
        "correlations": corr,
    }

if __name__ == "__main__":
    # Test with sample data
    sample_trades = [100, -50, 200, -30, 150, -80, 120, -40, 180, -60]
    metrics = compute_risk_metrics(sample_trades)
    print(json.dumps(metrics, indent=2))
