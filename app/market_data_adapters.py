"""
Flux Market Data Provider Adapters

Adapts existing provider fetch functions to the MarketDataBus architecture.
Each adapter returns a MarketDataRecord with full provenance.
"""

from __future__ import annotations

import time
import logging
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from app.market_data_bus import (
    MarketDataRecord,
    ProviderCapabilities,
    DataSourceTier,
    QualityGateResult,
    ProviderHealth,
    DataQualityGate,
)

from app.market_data import (
    fetch_yfinance as _existing_yf_fetch,
    fetch_twelvedata as _existing_td_fetch,
    fetch_alphavantage as _existing_av_fetch,
)

logger = logging.getLogger("flux.market_data")


# ── Symbol Normalization Maps ────────────────────────────────────────────────

# YFinance symbol mapping (expanded)
YF_SYMBOL_MAP = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "AUDUSD": "AUDUSD=X",
    "USDCHF": "USDCHF=X",
    "XAUUSD": "GC=F",
    "USDCAD": "USDCAD=X",
    "USDJPY": "JPY=X",
    "NZDUSD": "NZDUSD=X",
    "GBPJPY": "GBPJPY=X",
    "EURJPY": "EURJPY=X",
    "XAGUSD": "SI=F",
    "BTCUSDT": "BTC-USD",
    "ETHUSDT": "ETH-USD",
}

# TwelveData symbol format: BASE/QUOTE
def _to_td_symbol(symbol: str) -> str:
    if symbol.endswith("USDT"):
        return f"{symbol[:-4]}/USD"
    if len(symbol) == 6:
        return f"{symbol[:3]}/{symbol[3:]}"
    return symbol

# AlphaVantage uses from_symbol/to_symbol
def _to_av_symbols(symbol: str) -> tuple[str, str]:
    if symbol.endswith("USDT"):
        return symbol[:-4], "USD"
    if len(symbol) == 6:
        return symbol[:3], symbol[3:]
    return symbol, "USD"


# ── YFinance Adapter (Tier E — Research/Fallback) ───────────────────────────

def yfinance_adapter(symbol: str, timeframe: str = "1d", limit: int = 200) -> Optional[MarketDataRecord]:
    """Adapter for yfinance — Tier E research/fallback."""
    try:
        start_time = time.time()
        yf_symbol = YF_SYMBOL_MAP.get(symbol, symbol)
        
        df = _existing_yf_fetch(symbol, timeframe, limit)
        
        if df is None or df.empty:
            logger.warning(f"[yfinance] No data for {symbol}")
            return None
        
        last = df.iloc[-1]
        index_val = df.index[-1]
        
        # Parse timestamp
        if hasattr(index_val, "to_pydatetime"):
            ts = index_val.to_pydatetime()
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            else:
                ts = ts.astimezone(timezone.utc)
        else:
            ts = datetime.now(timezone.utc)
        
        # Map interval
        interval_map = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m",
                        "1h": "1h", "4h": "4h", "1d": "1d"}
        tf = interval_map.get(timeframe, timeframe)
        
        close = float(last["close"])
        open_p = float(last["open"])
        high = float(last["high"])
        low = float(last["low"])
        volume = float(last["volume"])
        
        latency = time.time() - start_time
        
        return MarketDataRecord(
            source="yfinance",
            source_tier=DataSourceTier.TIER_E_RESEARCH,
            source_symbol=yf_symbol,
            canonical_symbol=symbol,
            timestamp=ts,
            received_at=datetime.now(timezone.utc),
            timeframe=tf,
            open=open_p,
            high=high,
            low=low,
            close=close,
            volume=volume,
            quality_status=QualityGateResult.PASS,
        )
    except Exception as e:
        logger.error(f"[yfinance] Failed for {symbol}: {e}")
        return None


# ── TwelveData Adapter (Tier A — Official Provider) ──────────────────────────

def twelvedata_adapter(symbol: str, timeframe: str = "1d", limit: int = 200) -> Optional[MarketDataRecord]:
    """Adapter for TwelveData — Tier A official provider."""
    try:
        start_time = time.time()
        td_symbol = _to_td_symbol(symbol)
        
        df = _existing_td_fetch(symbol, timeframe, limit)
        
        if df is None or df.empty:
            logger.warning(f"[twelvedata] No data for {symbol}")
            return None
        
        last = df.iloc[-1]
        index_val = df.index[-1]
        
        # Parse timestamp
        if hasattr(index_val, "to_pydatetime"):
            ts = index_val.to_pydatetime()
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            else:
                ts = ts.astimezone(timezone.utc)
        else:
            ts = datetime.now(timezone.utc)
        
        interval_map = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min",
                        "1h": "1h", "4h": "4h", "1d": "1day"}
        tf = interval_map.get(timeframe, timeframe)
        
        close = float(last["close"])
        open_p = float(last["open"])
        high = float(last["high"])
        low = float(last["low"])
        volume = float(last["volume"])
        
        latency = time.time() - start_time
        
        return MarketDataRecord(
            source="twelvedata",
            source_tier=DataSourceTier.TIER_A_OFFICIAL,
            source_symbol=td_symbol,
            canonical_symbol=symbol,
            timestamp=ts,
            received_at=datetime.now(timezone.utc),
            timeframe=tf,
            open=open_p,
            high=high,
            low=low,
            close=close,
            volume=volume,
            quality_status=QualityGateResult.PASS,
        )
    except Exception as e:
        logger.error(f"[twelvedata] Failed for {symbol}: {e}")
        return None


# ── AlphaVantage Adapter (Tier A — Official Provider) ────────────────────────

def alphavantage_adapter(symbol: str, timeframe: str = "1d", limit: int = 200) -> Optional[MarketDataRecord]:
    """Adapter for AlphaVantage — Tier A official provider."""
    try:
        start_time = time.time()
        base, quote = _to_av_symbols(symbol)
        
        df = _existing_av_fetch(symbol, timeframe, limit)
        
        if df is None or df.empty:
            logger.warning(f"[alphavantage] No data for {symbol}")
            return None
        
        last = df.iloc[-1]
        index_val = df.index[-1]
        
        # Parse timestamp
        if hasattr(index_val, "to_pydatetime"):
            ts = index_val.to_pydatetime()
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            else:
                ts = ts.astimezone(timezone.utc)
        else:
            ts = datetime.now(timezone.utc)
        
        interval_map = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min",
                        "1h": "1h", "4h": "4h", "1d": "1day"}
        tf = interval_map.get(timeframe, timeframe)
        
        close = float(last["close"])
        open_p = float(last["open"])
        high = float(last["high"])
        low = float(last["low"])
        volume = float(last["volume"])
        
        latency = time.time() - start_time
        
        return MarketDataRecord(
            source="alphavantage",
            source_tier=DataSourceTier.TIER_A_OFFICIAL,
            source_symbol=f"{base}/{quote}",
            canonical_symbol=symbol,
            timestamp=ts,
            received_at=datetime.now(timezone.utc),
            timeframe=tf,
            open=open_p,
            high=high,
            low=low,
            close=close,
            volume=volume,
            quality_status=QualityGateResult.PASS,
        )
    except Exception as e:
        logger.error(f"[alphavantage] Failed for {symbol}: {e}")
        return None


# ── Provider Adapter Registry ────────────────────────────────────────────────

ADAPTER_MAP = {
    "yfinance": yfinance_adapter,
    "twelvedata": twelvedata_adapter,
    "alphavantage": alphavantage_adapter,
}


def get_adapter(name: str):
    """Get an adapter function by provider name."""
    return ADAPTER_MAP.get(name)


def register_default_providers(bus):
    """Register the default providers on a MarketDataBus instance."""
    from app.market_data_bus import ProviderCapabilities, DataSourceTier
    
    # Tier E — Research/Fallback
    bus.register_provider(
        "yfinance",
        DataSourceTier.TIER_E_RESEARCH,
        ProviderCapabilities(
            realtime=False,
            historical=True,
            ticks=False,
            bid_ask=False,
            ohlc=True,
            volume=True,
            websocket=False,
            auth_required=False,
            free_tier=True,
            supported_timeframes=["1m", "5m", "15m", "30m", "1h", "4h", "1d"],
            supported_symbols=list(YF_SYMBOL_MAP.keys()),
            historical_depth="~2 years (daily)",
            rate_limits="unlimited (but rate-limited by Yahoo)",
        ),
        adapter_func=yfinance_adapter,
        notes="Community wrapper — research/fallback only. Not Tier A.",
    )
    
    # Tier A — Official Provider
    bus.register_provider(
        "twelvedata",
        DataSourceTier.TIER_A_OFFICIAL,
        ProviderCapabilities(
            realtime=False,  # REST-only in current implementation
            historical=True,
            ticks=False,
            bid_ask=False,
            ohlc=True,
            volume=True,
            websocket=True,  # API supports WebSocket
            auth_required=True,
            free_tier=True,
            supported_timeframes=["1m", "5m", "15m", "30m", "1h", "4h", "1d"],
            supported_symbols=list(YF_SYMBOL_MAP.keys()),
            historical_depth="varies by plan",
            rate_limits="varies by plan",
        ),
        adapter_func=twelvedata_adapter,
        notes="Official provider. Requires API key (TWELVEDATA_API_KEY).",
    )
    
    # Tier A — Official Provider
    bus.register_provider(
        "alphavantage",
        DataSourceTier.TIER_A_OFFICIAL,
        ProviderCapabilities(
            realtime=False,
            historical=True,
            ticks=False,
            bid_ask=False,
            ohlc=True,
            volume=True,
            websocket=False,
            auth_required=True,
            free_tier=True,
            supported_timeframes=["1m", "5m", "15m", "30m", "1h", "4h", "1d"],
            supported_symbols=list(YF_SYMBOL_MAP.keys()),
            historical_depth="compact/full",
            rate_limits="5 requests/minute (free)",
        ),
        adapter_func=alphavantage_adapter,
        notes="Official provider. Requires API key (ALPHAVANTAGE_API_KEY). Free tier: 5 req/min.",
    )
    
    # Set canonical/fallback for FX symbols
    fx_symbols = ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDCAD", "USDJPY", "NZDUSD"]
    metals_symbols = ["XAUUSD", "XAGUSD"]
    crypto_symbols = ["BTCUSDT", "ETHUSDT"]
    
    for sym in fx_symbols + metals_symbols + crypto_symbols:
        bus.set_canonical(sym, "twelvedata")  # Preferred: Tier A
        bus.set_fallback(sym, "alphavantage")  # Fallback: Tier A
        # yfinance is implicitly a research fallback (not in canonical chain)
    
    logger.info("Default providers registered on market data bus")


# ── Provider Verification ────────────────────────────────────────────────────

def verify_provider_adapter(name: str, symbol: str = "EURUSD", timeframe: str = "1d") -> dict:
    """Verify a provider adapter by running a real fetch and checking results."""
    from app.market_data_bus import ProviderHealthManager, ProviderHealth
    
    adapter = get_adapter(name)
    if adapter is None:
        return {
            "provider": name,
            "status": "NO_ADAPTER",
            "error": "No adapter function found",
        }
    
    try:
        result = adapter(symbol, timeframe, limit=200)
        if result is None:
            return {
                "provider": name,
                "status": "FAILED_TEST",
                "error": "Adapter returned None",
                "symbol": symbol,
                "timeframe": timeframe,
            }
        
        # Check quality
        quality_gate = DataQualityGate()
        quality_result = quality_gate.validate(result)
        
        return {
            "provider": name,
            "status": "VERIFIED" if quality_result == QualityGateResult.PASS else "PARTIALLY_VERIFIED",
            "symbol": symbol,
            "timeframe": timeframe,
            "source": result.source,
            "source_tier": result.source_tier.value,
            "timestamp": result.timestamp.isoformat() if result.timestamp else None,
            "close": result.close,
            "open": result.open,
            "high": result.high,
            "low": result.low,
            "volume": result.volume,
            "quality_status": quality_result.value,
            "quality_notes": result.quality_notes,
            "source_symbol": result.source_symbol,
            "canonical_symbol": result.canonical_symbol,
        }
    except Exception as e:
        return {
            "provider": name,
            "status": "FAILED_TEST",
            "error": str(e),
            "symbol": symbol,
            "timeframe": timeframe,
        }


def run_provider_verification(bus, symbol: str = "EURUSD", output_path: Optional[str] = None):
    """Verify all registered providers and return a scorecard."""
    scorecard = {}
    
    for name in bus.registry.providers.keys():
        result = verify_provider_adapter(name, symbol)
        scorecard[name] = result
        
        # Update health state
        status_map = {
            "VERIFIED": "healthy",
            "PARTIALLY_VERIFIED": "degraded",
            "FAILED_TEST": "failed",
            "NO_ADAPTER": "failed",
            "DOCUMENTED_ONLY": "degraded",
        }
        health_status = ProviderHealth(status_map.get(result["status"], "failed"))
        bus.health_manager.record_success(name, 0.0) if result["status"] == "VERIFIED" else \
        bus.health_manager.record_failure(name, result.get("error", "unknown"))
    
    if output_path:
        import json
        with open(output_path, "w") as f:
            json.dump(scorecard, f, indent=2, default=str)
    
    return scorecard
