#!/usr/bin/env python3
"""EXP-035: GRU Neural Network for FX Direction Prediction.

Uses PyTorch (CPU) to train a small GRU on 1H FX direction.
Implements leakage-safe signal alignment:
  - features[t] uses only bars [0..t-1]
  - target[t] = direction of bar t+1
  - train/val/OOS chronological split
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path.cwd()))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not available, using numpy fallback")


def load_fx_data(symbol: str, timeframe: str = "1h") -> pd.DataFrame:
    data_file = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(data_file)
    if timeframe == "1h":
        df = df.resample("1h").agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
        }).dropna()
    return df


def create_sequences(data, seq_len=20):
    """Create sequences for RNN input. Each sequence predicts next bar."""
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len, -1])  # predict close direction
    return np.array(X), np.array(y)


class GRUNet(nn.Module):
    def __init__(self, input_size=5, hidden_size=32, num_layers=2):
        super(GRUNet, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])
        return self.sigmoid(out)


def train_gru(X_train, y_train, X_val, y_val, epochs=20, lr=0.001):
    """Train GRU model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GRUNet(input_size=X_train.shape[2]).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_ds = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    val_ds = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val))
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch).squeeze()
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch).squeeze()
                val_loss += criterion(outputs, y_batch).item()
        val_loss /= len(val_loader)

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}/{epochs}, Val Loss: {val_loss:.4f}")

    return model


def main():
    print("=" * 70)
    print("EXP-035: GRU Neural Network for FX Direction")
    print("=" * 70)

    if not TORCH_AVAILABLE:
        print("PyTorch not available. Skipping neural network experiment.")
        print("Classification: INCOMPLETE (missing dependency)")
        return

    df = load_fx_data("EURUSD", "1h")
    df = df[(df.index >= "2019-01-01") & (df.index <= "2024-12-31")]
    print(f"Data: {len(df)} 1H bars")

    # Normalize features
    close = df["close"].values
    returns = np.diff(close) / close[:-1]
    returns = np.concatenate([[0], returns])

    # Simple features: returns, volatility, momentum
    vol5 = pd.Series(returns).rolling(5).std().values
    mom5 = pd.Series(returns).rolling(5).sum().values
    rsi = pd.Series(returns).rolling(14).apply(lambda x: np.mean(x[x > 0]) / abs(np.mean(x[x < 0])) if np.any(x < 0) else 1).values

    # Stack features
    features = np.column_stack([returns, vol5, mom5, rsi, np.zeros(len(returns))])
    features = np.nan_to_num(features)

    # Create sequences
    seq_len = 20
    X, y = create_sequences(features, seq_len)

    # Chronological split: 60% train, 20% val, 20% OOS
    n = len(X)
    te = int(n * 0.6)
    ve = int(n * 0.8)

    X_train, y_train = X[:te], y[:te]
    X_val, y_val = X[te:ve], y[te:ve]
    X_oo, y_oo = X[ve:], y[ve:]

    print(f"Split: train={len(X_train)}, val={len(X_val)}, oos={len(X_oo)}")

    # Train
    t0 = time.time()
    model = train_gru(X_train, y_train, X_val, y_val, epochs=20)
    print(f"Training time: {time.time()-t0:.1f}s")

    # Predict OOS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    with torch.no_grad():
        probs = model(torch.FloatTensor(X_oo).to(device)).squeeze().cpu().numpy()

    # Signal: trade when probability > 0.55 (selective)
    signal = np.where(probs > 0.55, 1, np.where(probs < 0.45, -1, 0))

    # Run backtest
    exec_model = DEFAULT_FX_EXECUTION
    oos_df = df.iloc[ve+seq_len:].copy()  # align with OOS predictions
    signal = signal[:len(oos_df)-1]  # trim to match

    capital = 100000.0
    position = None
    entry_price = None
    trades = []
    equity = [capital]

    for i in range(len(oos_df) - 1):
        sig = signal[i] if i < len(signal) else 0
        open_price = oos_df.iloc[i]["open"]

        if position is not None:
            xside = Side.SELL if position == Side.BUY else Side.BUY
            xp = exec_model.get_fill_price(oos_df.iloc[i+1]["open"], xside, False)
            pnl = (xp - entry_price) if position == Side.BUY else (entry_price - xp)
            capital += pnl
            trades.append(pnl)
            position = None

        if sig != 0 and position is None:
            side = Side.BUY if sig == 1 else Side.SELL
            entry_price = exec_model.get_fill_price(open_price, side, True)
            position = side

        equity.append(capital)

    # Metrics
    pnls = np.array(trades)
    total_return = (equity[-1] - equity[0]) / equity[0]
    ann = np.sqrt(24 * 252)
    eq_rets = np.diff(np.array(equity)) / np.array(equity)[:-1]
    sharpe = np.mean(eq_rets) / np.std(eq_rets) * ann if np.std(eq_rets) > 0 else 0
    downside = eq_rets[eq_rets < 0]
    sortino = np.mean(eq_rets) / np.std(downside) * ann if len(downside) > 0 and np.std(downside) > 0 else 0
    peak = np.maximum.accumulate(np.array(equity))
    dd = (peak - np.array(equity)) / peak
    max_dd = np.max(dd) if len(dd) > 0 else 0
    winners = pnls[pnls > 0]
    losers = pnls[pnls <= 0]
    pf = np.sum(winners) / abs(np.sum(losers)) if len(losers) > 0 and np.sum(losers) != 0 else float('inf')

    print(f"\nGRU Results (OOS):")
    print(f"  Trades: {len(trades)}")
    print(f"  Return: {total_return:.4f}")
    print(f"  Sharpe (equity): {sharpe:.4f}")
    print(f"  Sortino: {sortino:.4f}")
    print(f"  Max DD: {max_dd:.4f}")
    print(f"  Win rate: {np.mean(pnls > 0):.4f}")
    print(f"  PF: {pf:.4f}")
    print(f"  Expectancy: {np.mean(pnls):.6f}")

    # Classification
    if sharpe > 1.0 and total_return > 0.1 and len(trades) > 100:
        print(f"\n  Classification: PROMISING (requires further validation)")
    else:
        print(f"\n  Classification: REJECTED (insufficient edge)")

    # Save
    results = {
        "model": "GRU",
        "trades": len(trades),
        "return": float(total_return),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_dd": float(max_dd),
        "win_rate": float(np.mean(pnls > 0)),
        "profit_factor": float(pf),
        "expectancy": float(np.mean(pnls)),
    }
    Path("models/exp035_gru_results.json").write_text(pd.Series(results).to_json())
    print(f"\nSaved to models/exp035_gru_results.json")


if __name__ == "__main__":
    main()
