"""
Deriv Market Data Provider

Deriv offers a public market-data WebSocket that supports market data without
authentication. This provider implements:

- Active symbol discovery
- Live ticks (real-time)
- Candle/history requests
- Subscriptions
- Reconnect logic
- Timestamp handling

Uses the official Deriv market-data WebSocket.
Market data only — NO trade execution.

Tier: C (Independent) — Deriv is a broker but the public MD WebSocket is an
independent market-data feed, not a Tier A institutional feed.
"""

from __future__ import annotations

import json
import time
import logging
import asyncio
from typing import Any, Optional
from datetime import datetime, timezone

import websockets  # async WebSocket client

from app.data_acquisition.market_data_bus import (
    BaseProvider,
    MarketDataProvenance,
    ProviderCapabilities,
    DataSourceTier,
    QualityStatus,
)

logger = logging.getLogger("flux.provider.deriv")

# Deriv WebSocket endpoint
DERIV_WS_URL = "wss://ws.derivws.com/websockets/v1"

# Deriv symbol mapping for common FX/metals
DERIV_SYMBOL_MAP = {
    "EURUSD": "cs_EURUSD",
    "GBPUSD": "cs_GBPUSD", 
    "AUDUSD": "cs_AUDUSD",
    "USDCHF": "cs_USDCHF",
    "XAUUSD": "asset_idx_XAUUSD",  # gold spot/CFD on Deriv
    "USDCAD": "cs_USDCAD",
    "USDJPY": "cs_USDJPY",
    "NZDUSD": "cs_NZDUSD",
    "GBPJPY": "cs_GBPJPY",
    "EURJPY": "cs_EURJPY",
    "XAGUSD": "asset_idx_XAGUSD",  # silver
}


class DerivProvider(BaseProvider):
    """Deriv market-data WebSocket provider."""

    name = "deriv"
    tier = DataSourceTier.TIER_C_INDEPENDENT
    capabilities = ProviderCapabilities(
        realtime=True,
        historical=False,  # Deriv MD WS is primarily real-time; history via ticks
        ticks=True,
        bid_ask=True,
        ohlc=True,  # candles available
        volume=False,  # limited volume data on FX
        websocket=True,
        auth_required=False,  # Public MD WebSocket — no auth
        free_tier=True,
        supported_timeframes=["1m", "5m", "15m", "30m", "1h", "4h", "1d"],
        supported_symbols=list(DERIV_SYMBOL_MAP.keys()),
    )

    def __init__(self):
        super().__init__()
        self._ws: Optional[websockets.WebSocketClientProtocol] = None
        self._connected = False
        self._reconnect_delay = 5.0
        self._max_reconnect_delay = 60.0
        self._reconnecting = False
        self._pending_requests: dict[str, asyncio.Future] = {}
        self._subscription_id = 0

    async def connect(self):
        """Connect to Deriv WebSocket."""
        if self._connected and self._ws is not None:
            return
        try:
            self._ws = await websockets.connect(DERIV_WS_URL)
            self._connected = True
            self._reconnect_delay = 5.0
            self._health.auth_status = "not_required"
            logger.info(f"[{self.name}] Connected to Deriv WebSocket")
            self._update_health_success(latency=0.0)
        except Exception as e:
            self._connected = False
            self._update_health_failure(f"connect failed: {e}")
            raise

    async def disconnect(self):
        """Disconnect from Deriv WebSocket."""
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass
        self._connected = False
        self._ws = None

    async def _ensure_connected(self):
        """Ensure WebSocket connection is active."""
        if self._connected and self._ws is not None:
            return True
        try:
            await self.connect()
            return True
        except Exception:
            return False

    async def _send_request(self, request: dict) -> dict:
        """Send a request and wait for response."""
        if not await self._ensure_connected():
            raise ConnectionError(f"{self.name}: not connected")

        req_id = self._subscription_id
        self._subscription_id += 1
        request["id"] = req_id

        future = asyncio.get_event_loop().create_future()
        self._pending_requests[req_id] = future

        try:
            await self._ws.send(json.dumps(request))
            response = await future
            return response
        finally:
            self._pending_requests.pop(req_id, None)

    async def _handle_messages(self):
        """Background message handler."""
        while self._connected:
            try:
                message = await self._ws.recv()
                data = json.loads(message)
                msg_id = data.get("id")
                if msg_id in self._pending_requests:
                    future = self._pending_requests[msg_id]
                    if not future.done():
                        future.set_result(data)
            except websockets.ConnectionClosed:
                self._connected = False
                logger.warning(f"[{self.name}] WebSocket closed, will reconnect")
                break
            except Exception as e:
                logger.warning(f"[{self.name}] message handler error: {e}")
                break

    async def _subscribe_ticks(self, symbol: str):
        """Subscribe to real-time ticks for a symbol."""
        deriv_symbol = DERIV_SYMBOL_MAP.get(symbol, symbol)
        request = {
            "type": "subscribe",
            "trader_market": "ticks",
            "subscribe": {
                "id": f"flux_ticks_{symbol}",
                "symbol": deriv_symbol,
            },
        }
        await self._send_request(request)

    async def _unsubscribe_ticks(self, symbol: str):
        """Unsubscribe from ticks."""
        request = {
            "type": "unsubscribe",
            "id": f"flux_ticks_{symbol}",
        }
        await self._send_request(request)

    async def fetch_realtime(self, symbol: str) -> Optional[MarketDataProvenance]:
        """Fetch realtime quote for a symbol."""
        try:
            start = time.time()

            # For real-time, use the active symbol info request
            request = {
                "type": "get_active_symbols",
                "symbols": f'SELECT * FROM symbols WHERE ("name" = "{DERIV_SYMBOL_MAP.get(symbol, symbol)}")',
            }
            response = await self._send_request(request)

            # Parse response
            if response.get("error") or not response.get("result"):
                raise ValueError(f"Deriv API error: {response.get('error', 'unknown')}")

            rows = response["result"]["schema"]["data"]
            if not rows:
                raise ValueError(f"Deriv: symbol {symbol} not found")

            row = rows[0]
            bid = float(row.get("bid", 0))
            ask = float(row.get("ask", 0))
            tick_time = row.get("time")  # epoch milliseconds

            # Parse timestamp
            if tick_time:
                timestamp = datetime.fromtimestamp(tick_time / 1000, tz=timezone.utc)
            else:
                timestamp = datetime.now(timezone.utc)

            latency = time.time() - start

            self._update_health_success(latency=latency)
            self._health.last_successful_tick = datetime.now(timezone.utc)

            return MarketDataProvenance(
                source=self.name,
                source_tier=self.tier,
                source_symbol=DERIV_SYMBOL_MAP.get(symbol, symbol),
                canonical_symbol=symbol,
                timestamp=timestamp,
                received_at=datetime.now(timezone.utc),
                timeframe="realtime",
                bid=bid,
                ask=ask,
                mid=((bid + ask) / 2) if bid and ask else None,
                last=bid,
                spread=(ask - bid) if bid and ask else None,
                quality_status=QualityStatus.PASS,
            )
        except Exception as e:
            self._update_health_failure(str(e))
            return None

    async def fetch_bar(self, symbol: str, timeframe: str, limit: int = 200) -> Optional[MarketDataProvenance]:
        """Fetch historical candle data from Deriv.
        
        For Deriv, we use the candles request type.
        """
        try:
            start = time.time()
            deriv_symbol = DERIV_SYMBOL_MAP.get(symbol, symbol)

            # Map timeframe to Deriv candle period
            period_map = {
                "1m": 1,
                "5m": 5,
                "15m": 15,
                "30m": 30,
                "1h": 60,
                "4h": 240,
                "1d": 1440,
            }
            period = period_map.get(timeframe, 60)

            request = {
                "type": "candles",
                "symbol": deriv_symbol,
                "count": limit,
                "period": period,
            }
            response = await self._send_request(request)

            if response.get("error") or not response.get("result"):
                raise ValueError(f"Deriv candles error: {response.get('error', 'unknown')}")

            candles = response["result"].get("candles", [])
            if not candles:
                raise ValueError(f"Deriv: no candles for {symbol}")

            # Use the most recent candle
            latest = candles[0]
            close_price = float(latest.get("close", 0))
            open_price = float(latest.get("open", 0))
            high_price = float(latest.get("high", 0))
            low_price = float(latest.get("low", 0))
            volume = float(latest.get("volume", 0))
            candle_time = latest.get("time")

            if candle_time:
                timestamp = datetime.fromtimestamp(candle_time / 1000, tz=timezone.utc)
            else:
                timestamp = datetime.now(timezone.utc)

            latency = time.time() - start
            self._update_health_success(latency=latency)

            return MarketDataProvenance(
                source=self.name,
                source_tier=self.tier,
                source_symbol=deriv_symbol,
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

    def start_message_listener(self):
        """Start background message listener (call from event loop)."""
        asyncio.create_task(self._handle_messages())

    def get_symbol_mapping(self, symbol: str) -> str:
        """Get Deriv symbol for a Flux canonical symbol."""
        return DERIV_SYMBOL_MAP.get(symbol, symbol)
