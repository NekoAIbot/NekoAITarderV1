# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**NekoAITarderV1** is an AI-powered trading bot for forex and crypto markets with model training, backtesting, and Telegram/MT5 integration. It follows a parquet-first data architecture for production training and backtesting.

## Key Commands

### Data Preparation (Parquet-First)

```bash
# Download FX Dukascopy data to parquet
python scripts/download_fx_dukascopy_parquet.py \
  --pairs EURUSD USDJPY GBPUSD USDCHF AUDUSD \
  --start-year 2016 --end-year 2025 \
  --output-dir data/raw/fx

# Download crypto OHLCV to parquet
python scripts/download_crypto_parquet.py \
  --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT ADAUSDT DOTUSDT XRPUSDT \
  --timeframe 1m --period 60d \
  --output-dir data/raw/crypto
```

### Production Training & Backtesting

```bash
# Train models (walk-forward CV, regime-aware, threshold search)
python scripts/production_train.py --timeframe 1m --data-mode parquet-only --limit 10000

# Backtest using saved training threshold
python scripts/production_backtest.py --bundle models/production/best_production_bundle.joblib --timeframe 1m --data-mode parquet-only
```

### Running the Bot

```bash
# Main entry point - runs scheduler with trading, heartbeat, daily summary, retrain/backtest
python run.py

# Or via app module
python -m app.main
```

### Other Training Scripts

```bash
# Legacy/alternative training
python scripts/train_models.py
python scripts/train_and_select.py
python scripts/walk_forward_train.py

# Hyperparameter tuning
python scripts/tune_models.py
python scripts/tune_xgb.py
```

## Architecture

### Core Components

**Entry Points:**
- `run.py` - Main entry point, loads env first, starts scheduler
- `app/main.py` - Alternative entry point

**Scheduler (`app/scheduler.py`):**
- Runs trading job every `TRADING_INTERVAL_MINUTES` (default 5 min, 30s in TEST_MODE)
- Hourly heartbeat to Telegram
- Daily reset at 00:00, summary at 23:59
- Auto retrain & backtest every 6 hours via subprocess calls to `scripts/train_models.py` and `scripts/run_backtest.py`

**Trading Logic (`app/trading.py`):**
- Fetches market data, news sentiment
- Uses regime-aware models from `models/production/fx_regime_models.joblib` (3 volatility regimes)
- Falls back to `MomentumModel` if production models unavailable
- Computes SL/TP based on pip values
- Sends formatted signals to Telegram (user + channel)
- Opens/closes trades via MT5 handler
- Logs all trade events

**Market Data (`app/market_data.py`):**
- Multi-provider: yfinance → TwelveData → AlphaVantage → random fallback
- Caches to `~/.nekoai/cache/market_data/` (TTL 5 min)
- Supports timeframes: 1m, 5m, 15m, 30m, 1h, 4h, 1d
- Resampling for 4h from 1h data

**MT5 Handler (`app/mt5_handler.py`):**
- Real MT5 or mock mode (`USE_MOCK_MT5=true`)
- Auto-detects broker symbol names
- Computes SL/TP respecting broker min distance and 1% risk
- Multiple fill modes (RETURN, IOC, FOK)
- Auto-closes profitable positions on position limit
- Position monitoring with P/L aggregation

**Models (`app/models/`):**
- `feature_builder.py` - Shared feature engineering (returns, MAs, RSI, ATR, ADX, BB, MACD, OBV, sentiment)
- `rf_model.py` - RandomForest classifier with pipeline
- `xgb_model.py` - XGBoost regressor (scikit-learn compatible)
- `lstm_model.py` / `cnn_model.py` - Keras sequence models
- `ai_model.py` - XGBClassifier with custom featurization
- `ensemble.py` - Averages predictions from RF, XGB, LSTM, CNN
- `momentum_model.py` - Simple heuristic fallback
- `rl_agent.py` / `rl_env.py` - PPO-based RL agent

**Production Training (`scripts/production_train.py`):**
- Regime-aware: 3 volatility regimes (percentile-based on 200-bar rolling std, ranked over 500 bars)
- Walk-forward validation with embargo
- Auto-disables regimes with IC < threshold (default 0.04)
- Top-N% signal filtering (default 10%)
- Saves bundle with models, features, metadata to `models/production/fx_regime_models.joblib`

**Production Backtest (`scripts/production_backtest.py`):**
- Compatible with production_train.py regime models
- Cost-aware strict OOS simulation
- Monte Carlo permutation test (500 runs)
- Outputs JSON report with trades, win rate, Sharpe, max drawdown, MC stats

**News/Sentiment (`app/news.py`, `app/news_sentiment.py`):**
- FinBERT (ProsusAI/finbert) for title sentiment
- NewsAPI for fetching headlines
- VADER fallback
- Time-windowed alignment to market data

**Risk Manager (`app/risk_manager.py`):**
- Persists lot size to `app/risk_state.json`
- Adjusts by `LOT_ADJUST_PERCENT` (default 10%) on win/loss
- Clamped to `LOT_MIN`/`LOT_MAX`

**State (`app/state.py`):**
- In-memory counters for uptime, trades, wins/losses, per-symbol counts
- Daily reset at midnight

**Telegram (`app/telegram_bot.py`):**
- Resilient session with retry/backoff
- Health check on import
- Separate `send_message` (user) and `send_message_channel` (channel)

## Configuration

All config via environment variables (see `config.py`):
- Telegram: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `TELEGRAM_CHANNEL_ID`
- MT5: `MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER`, `USE_MOCK_MT5`
- API Keys: `FOREX_API_KEY`, `TWELVEDATA_API_KEY`, `ALPHAVANTAGE_API_KEY`, `NEWSAPI_KEY`, `ECONOMIC_API_KEY`, `OPENAI_API_KEY`
- Trading: `TRADING_INTERVAL_MINUTES`, `SL_AMOUNT`, `TP_AMOUNT`, `LOT_MIN`, `LOT_MAX`, `LOT_BASE`, `LOT_ADJUST_PERCENT`
- Flags: `EXHAUSTIVE_SEARCH`, `TESTING_MODE`, `MOCK_TRADE_HOLD_SECONDS`

## Data Structure

```
data/
  raw/
    fx/           # Dukascopy parquet files (EURUSD_M1_2016_01.parquet, etc.)
    crypto/       # Crypto parquet files (BTCUSDT_1m.parquet, etc.)
  FX_DATA/
    PARQUET/      # Production training data (symlinks or copies of raw/fx)

models/
  production/
    fx_regime_models.joblib   # Main production bundle
    backtest_report.json      # Latest backtest results
  *.joblib / *.keras          # Individual model artifacts
```

## Key Patterns

1. **Parquet-first**: All production training/backtesting reads from parquet files, fails fast if missing
2. **Regime-aware**: Models trained per volatility regime, selected at inference time
3. **Walk-forward**: Leak-safe validation with embargo gaps
4. **Multi-provider data**: Graceful fallback chain for market data
5. **Telegram dual-channel**: User messages + channel broadcasts
6. **Mock mode**: `USE_MOCK_MT5=true` for testing without broker

## Dependencies

See `requirements.txt` - key packages:
- `pandas`, `numpy`, `scikit-learn`, `xgboost`, `optuna`, `tensorflow`
- `stable-baselines3`, `gym` (RL)
- `transformers`, `torch` (FinBERT)
- `python-telegram-bot`, `schedule` (bot runtime)
- `yfinance`, `newsapi-python` (data)
- `joblib` (model persistence)