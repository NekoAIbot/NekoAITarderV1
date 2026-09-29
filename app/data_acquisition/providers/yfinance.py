"""
YFinance Provider — Tier E (Research/Fallback)

YFinance is a community wrapper around Yahoo Finance data. It is retained as
a historical comparison and research fallback, NOT as Flux's trusted production
data source.

Tier E classification: research-only source.
Community wrapper, licensing/freshness unverified for production.
"""

from __future__ import annotations

import time
import logging
from typing import Optional
from datetime import datetime, timezone

import yfinance as yf

from app.data_acquisition.market_data_bus import (
    BaseProvider,
    MarketDataProvenance,
    ProviderCapabilities,
    DataSourceTier,
    QualityStatus,
)

logger = logging.getLogger("flux.provider.yfinance")

# YFinance symbol normalization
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
}


class YFinanceProvider(BaseProvider):
    """YFinance research/fallback provider (Tier E)."""

    name = "yfinance"
    tier = DataSourceTier.TIER_E_RESEARCH
    capabilities = ProviderCapabilities(
        realtime=False,  # yfinance is not real-time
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
    )

    def __init__(self):
        super().__init__()
        self._period_map = {
            "1d": "2y",
            "1h": "60d",
            "4h": "60d",
            "15m": "60d",
            "5m": "60d",
            "1m": "7d",
            "30m": "60d",
        }

    def fetch_bar(self, symbol: str, timeframe: str, limit: int = 200) -> Optional[MarketDataProvenance]:
        """Fetch historical bar data from yfinance."""
        try:
            start = time.time()
            yf_symbol = YF_SYMBOL_MAP.get(symbol, symbol)

            interval_map = {
                "1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m",
                "1h": "60m", "4h": "60m", "1d": "1d",
            }
            interval = interval_map.get(timeframe, "1d")
            period = self._period_map.get(timeframe, "7d")

            hist = yf.Ticker(yf_symbol).history(
                period=period,
                interval=interval,
                actions=False,
            )

            if hist.empty:
                self._update_health_failure(f"no data for {symbol}")
                return None

            # Get last row
            last = hist.iloc[-1]
            close_price = float(last["Close"])
            open_price = float(last["Open"])
            high_price = float(last["High"])
            low_price = float(last["Low"])
            volume = float(last["Volume"])

            # Timestamp from index
            index_val = hist.index[-1]
            if hasattr(index_val, "to_pydatetime"):
                timestamp = index_val.to_pydatetime()
                if timestamp.tzinfo is None:
                    timestamp = timestamp.replace(tzinfo=timezone.utc)
                else:
                    timestamp = timestamp.astimezone(timezone.utc)
            else:
                timestamp = datetime.now(timezone.utc)

            latency = time.time() - start
            self._update_health_success(latency=latency)

            return MarketDataProvenance(
                source=self.name,
                source_tier=self.tier,
                source_symbol=yf_symbol,
                canonical_symbol=symbol,
                timestamp=timestamp,
                received_at=datetime.now(timezone.utc),
                timeframe=timeframe,
                open=open_price,
                high=high_price,
                low=low_price,
                close=close_price,
                volume=volume,
                quality_status=QualityStatus.PASS,
            )
        except Exception as e:
            self._update_health_failure(str(e))
            return None

    def fetch_realtime(self, symbol: str) -> Optional[MarketDataProvenance]:
        """YFinance does not provide realtime data."""
        self._update_health_failure("yfinance does not support realtime data")
        return None
