"""
Market Data Acquisition Layer — Flux Data Bus

Architecture:
  Provider Registry → Provider Adapters → Normalization → Provenance → Quality Gate → Cross-Source Validation → Canonical Market State → Data Bus

Provider Tiers:
  Tier A — official/direct provider feeds (Dukascopy, Deriv, OANDA, Polygon, etc.)
  Tier B — official exchange feeds
  Tier C — independent/unofficial feeds (Biquote, verified open-source tooling)
  Tier D — macro/contextual data (FRED, ECB, BLS, BEA, Treasury)
  Tier E — research-only sources (yfinance)
"""

from __future__ import annotations

import json
import time
import logging
import asyncio
from enum import Enum
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Callable
from collections import defaultdict

import pandas as pd

logger = logging.getLogger("flux.market_data")


# ── Provider Tier Classification ──────────────────────────────────────────────

class DataSourceTier(Enum):
    TIER_A_OFFICIAL = "tier_a_official"
    TIER_B_EXCHANGE = "tier_b_exchange"
    TIER_C_INDEPENDENT = "tier_c_independent"
    TIER_D_MACRO = "tier_d_macro"
    TIER_E_RESEARCH = "tier_e_research"


# ── Provider Health States ───────────────────────────────────────────────────

class ProviderHealth(Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    STALE = "stale"
    FAILED = "failed"
    DISABLED = "disabled"


# ── Quality Gate Result ──────────────────────────────────────────────────────

class QualityGateResult(Enum):
    PASS = "pass"
    FAIL_FRESHNESS = "fail_freshness"
    FAIL_COMPLETENESS = "fail_completeness"
    FAIL_CHRONOLOGY = "fail_chronology"
    FAIL_DUPLICATES = "fail_duplicates"
    FAIL_GAPS = "fail_gaps"
    FAIL_PRICE_SANITY = "fail_price_sanity"
    FAIL_SPREAD_SANITY = "fail_spread_sanity"
    FAIL_CROSS_SOURCE = "fail_cross_source"
    FAIL_TIMESTAMP = "fail_timestamp"
    FAIL_BAR_INTEGRITY = "fail_bar_integrity"
    FAIL_UNKNOWN = "fail_unknown"


# ── Quality Gate Check ───────────────────────────────────────────────────────

@dataclass
class QualityGateCheck:
    name: str
    result: QualityGateResult
    detail: str = ""


# ── Market Data Record (with Provenance) ─────────────────────────────────────

@dataclass
class MarketDataRecord:
    """A single market data record with full provenance."""
    source: str                          # Provider name
    source_tier: DataSourceTier          # Tier classification
    source_symbol: str                   # Original symbol from provider
    canonical_symbol: str                # Flux canonical symbol
    timestamp: datetime                  # Provider's timestamp
    received_at: datetime                # When Flux received it
    timeframe: str                       # e.g. "1d", "1h", "5m"
    bid: Optional[float] = None
    ask: Optional[float] = None
    mid: Optional[float] = None
    last: Optional[float] = None
    open: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    close: Optional[float] = None
    volume: Optional[float] = None
    spread: Optional[float] = None
    quality_status: QualityGateResult = QualityGateResult.PASS
    quality_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "source_tier": self.source_tier.value,
            "source_symbol": self.source_symbol,
            "canonical_symbol": self.canonical_symbol,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "received_at": self.received_at.isoformat() if self.received_at else None,
            "timeframe": self.timeframe,
            "bid": self.bid,
            "ask": self.ask,
            "mid": self.mid,
            "last": self.last,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "spread": self.spread,
            "quality_status": self.quality_status.value,
            "quality_notes": self.quality_notes,
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to a single-row DataFrame."""
        return pd.DataFrame([{
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
        }], index=[self.timestamp])


# ── Provider Health State ────────────────────────────────────────────────────

@dataclass
class ProviderHealthState:
    provider_name: str
    status: ProviderHealth = ProviderHealth.HEALTHY
    last_successful_request: Optional[datetime] = None
    last_successful_tick: Optional[datetime] = None
    latency_seconds: float = 0.0
    error_rate: float = 0.0
    consecutive_failures: int = 0
    freshness_seconds: float = 0.0
    data_gap_detected: bool = False
    auth_status: str = "unknown"  # unknown, valid, invalid, not_required
    rate_limit_status: str = "unknown"  # unknown, ok, limited, exhausted


# ── Provider Capabilities ────────────────────────────────────────────────────

@dataclass
class ProviderCapabilities:
    """What a provider can actually deliver."""
    realtime: bool = False
    historical: bool = False
    ticks: bool = False
    bid_ask: bool = False
    ohlc: bool = False
    volume: bool = False
    websocket: bool = False
    auth_required: bool = False
    free_tier: bool = True
    supported_timeframes: list[str] = field(default_factory=list)
    supported_symbols: list[str] = field(default_factory=list)
    historical_depth: str = "unknown"
    rate_limits: str = "unknown"


# ── Provider Verification Report ─────────────────────────────────────────────

@dataclass
class ProviderVerification:
    """Verification result for a provider."""
    name: str
    status: str  # VERIFIED, PARTIALLY_VERIFIED, DOCUMENTED_ONLY, FAILED_TEST, UNAVAILABLE, NOT_SUITABLE
    official: bool
    authentication: str  # none, api_key, oauth, certificate
    free_tier_available: bool
    supported_symbols: list[str]
    supported_timeframes: list[str]
    realtime_capable: bool
    historical_capable: bool
    tick_capable: bool
    bid_ask_support: bool
    ohlc_support: bool
    volume_support: bool
    websocket_support: bool
    historical_depth: str
    rate_limits: str
    observed_reliability: str
    observed_latency_ms: str
    observed_failures: int
    notes: str


# ── Provider Registry ────────────────────────────────────────────────────────

class ProviderRegistry:
    """Registry of all known and active providers with health tracking."""

    def __init__(self):
        self.providers: dict[str, dict] = {}  # name -> provider metadata
        self.health: dict[str, ProviderHealthState] = {}

    def register(self, name: str, tier: DataSourceTier, capabilities: ProviderCapabilities,
                 adapter_func: Optional[Callable] = None, **metadata):
        """Register a provider in the registry."""
        self.providers[name] = {
            "name": name,
            "tier": tier,
            "capabilities": capabilities,
            "adapter": adapter_func,
            "metadata": metadata,
        }
        if name not in self.health:
            self.health[name] = ProviderHealthState(provider_name=name)
        logger.info(f"Registered provider: {name} (tier={tier.value})")

    def get_health(self, name: str) -> Optional[ProviderHealthState]:
        return self.health.get(name)

    def update_health(self, name: str, status: ProviderHealth, **kwargs):
        """Update provider health state."""
        if name not in self.health:
            self.health[name] = ProviderHealthState(provider_name=name)
        h = self.health[name]
        h.status = status
        for k, v in kwargs.items():
            setattr(h, k, v)
        h.last_successful_request = kwargs.get("last_successful_request", h.last_successful_request)

    def list_providers(self) -> dict:
        """Get all registered providers with current health."""
        result = {}
        for name, prov in self.providers.items():
            h = self.health.get(name, ProviderHealthState(provider_name=name))
            result[name] = {
                "name": name,
                "tier": prov["tier"].value,
                "status": h.status.value,
                "capabilities": {
                    k: v for k, v in prov["capabilities"].__dict__.items() if not k.startswith("_")
                },
                "health": {
                    "last_success": h.last_successful_request.isoformat() if h.last_successful_request else None,
                    "latency_s": h.latency_seconds,
                    "consecutive_failures": h.consecutive_failures,
                    "freshness_s": h.freshness_seconds,
                    "auth_status": h.auth_status,
                    "rate_limit": h.rate_limit_status,
                }
            }
        return result

    def provider_status_summary(self, symbol: Optional[str] = None) -> str:
        """Generate a human-readable provider status summary."""
        lines = ["DATA STATUS"]
        lines.append("=" * 60)

        for name in sorted(self.providers.keys()):
            h = self.health.get(name, ProviderHealthState(provider_name=name))
            icon = {
                ProviderHealth.HEALTHY: "OK",
                ProviderHealth.DEGRADED: "DEG",
                ProviderHealth.STALE: "STL",
                ProviderHealth.FAILED: "FAIL",
                ProviderHealth.DISABLED: "OFF",
            }.get(h.status, "?")
            
            status_str = f"{icon} {name:15s}"
            
            # Add canonical/fallback indicators
            if symbol:
                canonical = self._get_canonical_for(symbol)
                fallback = self._get_fallback_for(symbol)
                if name == canonical:
                    status_str += " [CANONICAL]"
                elif name == fallback:
                    status_str += " [FALLBACK]"
            
            lines.append(status_str)
            lines.append(f"         tier={self.providers[name]['tier'].value}")
            lines.append(f"         last_success={h.last_successful_request.isoformat() if h.last_successful_request else 'never'}")
            lines.append(f"         latency={h.latency_seconds:.3f}s  failures={h.consecutive_failures}")

        return "\n".join(lines)

    def _get_canonical_for(self, symbol: str) -> Optional[str]:
        """Get canonical provider for a symbol. Override in subclass."""
        return None

    def _get_fallback_for(self, symbol: str) -> Optional[str]:
        """Get fallback provider for a symbol. Override in subclass."""
        return None


# ── Canonical Source Registry ────────────────────────────────────────────────

class CanonicalSourceRegistry:
    """Tracks which provider is canonical for which symbol."""

    def __init__(self):
        self.canonical: dict[str, str] = {}       # symbol -> provider_name
        self.fallback: dict[str, str] = {}        # symbol -> provider_name
        self.secondary: dict[str, list[str]] = defaultdict(list)  # symbol -> [provider names]

    def set_canonical(self, symbol: str, provider_name: str):
        self.canonical[symbol] = provider_name

    def set_fallback(self, symbol: str, provider_name: str):
        self.fallback[symbol] = provider_name

    def add_secondary(self, symbol: str, provider_name: str):
        if provider_name not in self.secondary[symbol]:
            self.secondary[symbol].append(provider_name)

    def get_canonical(self, symbol: str) -> Optional[str]:
        return self.canonical.get(symbol)

    def get_fallback(self, symbol: str) -> Optional[str]:
        return self.fallback.get(symbol)

    def get_all_for(self, symbol: str) -> list[str]:
        """Get all providers for a symbol in priority order."""
        canonical = self.canonical.get(symbol)
        fallback = self.fallback.get(symbol)
        secondaries = self.secondary.get(symbol, [])
        providers = []
        if canonical and canonical not in providers:
            providers.append(canonical)
        if fallback and fallback not in providers:
            providers.append(fallback)
        for s in secondaries:
            if s not in providers:
                providers.append(s)
        return providers

    def clear_symbol(self, symbol: str):
        """Clear all provider assignments for a symbol."""
        self.canonical.pop(symbol, None)
        self.fallback.pop(symbol, None)
        self.secondary.pop(symbol, None)


# ── Data Quality Gate ────────────────────────────────────────────────────────

class DataQualityGate:
    """Validates market data records before they reach models."""

    def __init__(self, max_age_seconds: int = 300, max_gap_bars: int = 3):
        self.max_age_seconds = max_age_seconds
        self.max_gap_bars = max_gap_bars

    def validate(self, record: MarketDataRecord, previous_records: Optional[list[MarketDataRecord]] = None) -> QualityGateResult:
        """Run all quality checks on a single record. Returns overall result."""
        checks = []

        # 1. Freshness
        checks.append(self._check_freshness(record))

        # 2. Completeness
        checks.append(self._check_completeness(record))

        # 3. Chronology
        checks.append(self._check_chronology(record))

        # 4. Duplicates
        if previous_records:
            checks.append(self._check_duplicates(record, previous_records))

        # 5. Gaps
        if previous_records:
            checks.append(self._check_gaps(record, previous_records))

        # 6. Price sanity
        checks.append(self._check_price_sanity(record))

        # 7. Spread sanity
        checks.append(self._check_spread_sanity(record))

        # 8. Timestamp consistency
        checks.append(self._check_timestamp_consistency(record))

        # 9. Bar integrity
        checks.append(self._check_bar_integrity(record))

        # Return worst result
        for check in checks:
            if check.result != QualityGateResult.PASS:
                record.quality_notes = [c.detail for c in checks if c.result != QualityGateResult.PASS]
                return check.result

        record.quality_notes = []
        return QualityGateResult.PASS

    def _check_freshness(self, record: MarketDataRecord) -> QualityGateCheck:
        now = datetime.now(timezone.utc)
        if record.timestamp is None:
            return QualityGateCheck("freshness", QualityGateResult.FAIL_FRESHNESS, "missing timestamp")
        age = (now - record.timestamp).total_seconds()
        if age > self.max_age_seconds:
            return QualityGateCheck("freshness", QualityGateResult.FAIL_FRESHNESS,
                                    f"stale: {age:.0f}s old (max {self.max_age_seconds}s)")
        return QualityGateCheck("freshness", QualityGateResult.PASS)

    def _check_completeness(self, record: MarketDataRecord) -> QualityGateCheck:
        required = ["open", "high", "low", "close"]
        missing = [f for f in required if getattr(record, f) is None]
        if missing:
            return QualityGateCheck("completeness", QualityGateResult.FAIL_COMPLETENESS,
                                    f"missing fields: {missing}")
        return QualityGateCheck("completeness", QualityGateResult.PASS)

    def _check_chronology(self, record: MarketDataRecord) -> QualityGateCheck:
        if record.timestamp is None:
            return QualityGateCheck("chronology", QualityGateResult.FAIL_CHRONOLOGY, "no timestamp")
        now = datetime.now(timezone.utc)
        if record.timestamp > now:
            return QualityGateCheck("chronology", QualityGateResult.FAIL_CHRONOLOGY,
                                    "timestamp in future")
        return QualityGateCheck("chronology", QualityGateResult.PASS)

    def _check_duplicates(self, record: MarketDataRecord, previous: list[MarketDataRecord]) -> QualityGateCheck:
        if not previous:
            return QualityGateCheck("duplicates", QualityGateResult.PASS)
        last = previous[-1]
        if (record.timestamp == last.timestamp and
            record.close == last.close and
            record.source == last.source):
            return QualityGateCheck("duplicates", QualityGateResult.FAIL_DUPLICATES,
                                    "duplicate bar detected")
        return QualityGateCheck("duplicates", QualityGateResult.PASS)

    def _check_gaps(self, record: MarketDataRecord, previous: list[MarketDataRecord]) -> QualityGateCheck:
        if not previous:
            return QualityGateCheck("gaps", QualityGateResult.PASS)
        last = previous[-1]
        if record.timestamp and last.timestamp:
            gap = (record.timestamp - last.timestamp).total_seconds()
            # Allow 2x expected bar interval
            bar_seconds = self._timeframe_to_seconds(record.timeframe)
            if bar_seconds and gap > bar_seconds * 2:
                return QualityGateCheck("gaps", QualityGateResult.FAIL_GAPS,
                                        f"gap of {gap:.0f}s (expected ~{bar_seconds}s)")
        return QualityGateCheck("gaps", QualityGateResult.PASS)

    def _check_price_sanity(self, record: MarketDataRecord) -> QualityGateCheck:
        close = record.close
        if close is None:
            return QualityGateCheck("price_sanity", QualityGateResult.PASS)  # skip if missing
        if close <= 0:
            return QualityGateCheck("price_sanity", QualityGateResult.FAIL_PRICE_SANITY,
                                    f"non-positive close: {close}")
        if close > 1_000_000:
            return QualityGateCheck("price_sanity", QualityGateResult.FAIL_PRICE_SANITY,
                                    f"implausibly high close: {close}")
        return QualityGateCheck("price_sanity", QualityGateResult.PASS)

    def _check_spread_sanity(self, record: MarketDataRecord) -> QualityGateCheck:
        bid = record.bid
        ask = record.ask
        if bid is None or ask is None:
            return QualityGateCheck("spread_sanity", QualityGateResult.PASS)  # skip
        if bid > ask:
            return QualityGateCheck("spread_sanity", QualityGateResult.FAIL_SPREAD_SANITY,
                                    f"bid ({bid}) > ask ({ask})")
        spread = ask - bid
        if spread < 0:
            return QualityGateCheck("spread_sanity", QualityGateResult.FAIL_SPREAD_SANITY,
                                    "negative spread")
        return QualityGateCheck("spread_sanity", QualityGateResult.PASS)

    def _check_timestamp_consistency(self, record: MarketDataRecord) -> QualityGateCheck:
        if record.timestamp is None:
            return QualityGateCheck("timestamp_consistency", QualityGateResult.PASS)
        if record.timestamp.tzinfo is None:
            return QualityGateCheck("timestamp_consistency", QualityGateResult.FAIL_TIMESTAMP,
                                    "naive timestamp (no timezone)")
        return QualityGateCheck("timestamp_consistency", QualityGateResult.PASS)

    def _check_bar_integrity(self, record: MarketDataRecord) -> QualityGateCheck:
        o = record.open
        h = record.high
        l = record.low
        c = record.close
        if None in (o, h, l, c):
            return QualityGateCheck("bar_integrity", QualityGateResult.PASS)  # skip
        if h < max(o, c):
            return QualityGateCheck("bar_integrity", QualityGateResult.FAIL_BAR_INTEGRITY,
                                    f"high ({h}) < max(open={o}, close={c})")
        if l > min(o, c):
            return QualityGateCheck("bar_integrity", QualityGateResult.FAIL_BAR_INTEGRITY,
                                    f"low ({l}) > min(open={o}, close={c})")
        return QualityGateCheck("bar_integrity", QualityGateResult.PASS)

    def _timeframe_to_seconds(self, timeframe: str) -> Optional[int]:
        mapping = {
            "1m": 60, "5m": 300, "15m": 900, "30m": 1800,
            "1h": 3600, "4h": 14400, "1d": 86400,
        }
        return mapping.get(timeframe)


# ── Cross-Source Validator ───────────────────────────────────────────────────

class CrossSourceValidator:
    """Validates agreement between multiple providers for the same symbol."""

    def __init__(self, max_deviation_pct: float = 0.001):
        self.max_deviation_pct = max_deviation_pct

    def validate_agreement(self, records: list[MarketDataRecord]) -> tuple[bool, str]:
        """Check if multiple providers agree on price. Returns (passed, note)."""
        if len(records) < 2:
            return True, "single source — no cross-validation available"

        closes = [r.close for r in records if r.close is not None]
        bids = [r.bid for r in records if r.bid is not None]
        asks = [r.ask for r in records if r.ask is not None]
        timestamps = [r.timestamp for r in records if r.timestamp is not None]

        if not closes:
            return False, "no overlapping close prices"

        # Check close price agreement
        base = closes[0]
        for c in closes[1:]:
            deviation = abs(c - base) / base if base != 0 else float('inf')
            if deviation > self.max_deviation_pct:
                return False, f"close disagreement: {deviation:.6%} deviation exceeds {self.max_deviation_pct:.6%}"

        # Check timestamp agreement
        if timestamps:
            min_ts = min(timestamps)
            max_ts = max(timestamps)
            ts_gap = (max_ts - min_ts).total_seconds()
            if ts_gap > 60:  # 1 minute
                return False, f"timestamp disagreement: {ts_gap:.0f}s gap"

        # Check spread consistency
        if bids and asks:
            spreads = [a - b for b, a in zip(bids, asks) if b is not None and a is not None]
            if spreads:
                avg_spread = sum(spreads) / len(spreads)
                for s in spreads:
                    if abs(s - avg_spread) / avg_spread > 0.5:  # 50% spread deviation
                        return False, f"spread inconsistency detected"

        return True, "cross-source agreement PASS"


# ── Provider Health Manager ───────────────────────────────────────────────────

class ProviderHealthManager:
    """Tracks and updates provider health states."""

    def __init__(self, registry: ProviderRegistry):
        self.registry = registry
        self.failure_history: dict[str, list[datetime]] = defaultdict(list)

    def record_success(self, provider_name: str, latency_seconds: float):
        """Record a successful provider request."""
        h = self.registry.health.get(provider_name)
        if h is None:
            return
        h.status = ProviderHealth.HEALTHY
        h.last_successful_request = datetime.now(timezone.utc)
        h.latency_seconds = latency_seconds
        h.consecutive_failures = 0
        self.failure_history[provider_name] = []

    def record_failure(self, provider_name: str, error: str, latency_seconds: float = 0.0):
        """Record a provider failure."""
        h = self.registry.health.get(provider_name)
        if h is None:
            return
        h.consecutive_failures += 1
        h.latency_seconds = latency_seconds

        now = datetime.now(timezone.utc)
        self.failure_history[provider_name].append(now)

        # Determine status
        recent = self.failure_history[provider_name][-10:]  # last 10 failures
        failure_rate = len(recent) / max(1, (now - (recent[0] if recent else now)).total_seconds() / 60)

        if h.consecutive_failures >= 5:
            h.status = ProviderHealth.FAILED
        elif h.consecutive_failures >= 3:
            h.status = ProviderHealth.STALE
        elif failure_rate > 0.5:
            h.status = ProviderHealth.DEGRADED
        else:
            h.status = ProviderHealth.HEALTHY

    def is_healthy(self, provider_name: str) -> bool:
        h = self.registry.health.get(provider_name)
        return h is not None and h.status == ProviderHealth.HEALTHY

    def is_usable(self, provider_name: str) -> bool:
        h = self.registry.health.get(provider_name)
        return h is not None and h.status in (ProviderHealth.HEALTHY, ProviderHealth.DEGRADED)

    def get_failure_rate(self, provider_name: str) -> float:
        history = self.failure_history.get(provider_name, [])
        if len(history) < 2:
            return 0.0
        now = datetime.now(timezone.utc)
        window_start = history[0]
        window_minutes = max(1, (now - window_start).total_seconds() / 60)
        return len(history) / window_minutes


# ── Market Data Bus ──────────────────────────────────────────────────────────

class MarketDataBus:
    """Central market data bus coordinating providers, quality, failover, and canonical state."""

    def __init__(self):
        self.registry = ProviderRegistry()
        self.canonical = CanonicalSourceRegistry()
        self.quality_gate = DataQualityGate()
        self.cross_validator = CrossSourceValidator()
        self.health_manager = ProviderHealthManager(self.registry)
        self._rolling_buffer: dict[str, list[MarketDataRecord]] = defaultdict(list)
        self._buffer_max_size = 1000

    def register_provider(self, name: str, tier: DataSourceTier, capabilities: ProviderCapabilities,
                          adapter_func: Optional[Callable] = None, **metadata):
        self.registry.register(name, tier, capabilities, adapter_func, **metadata)

    def get_canonical_provider(self, symbol: str) -> Optional[str]:
        return self.canonical.get_canonical(symbol)

    def set_canonical(self, symbol: str, provider_name: str):
        self.canonical.set_canonical(symbol, provider_name)
        logger.info(f"Canonical source for {symbol}: {provider_name}")

    def set_fallback(self, symbol: str, provider_name: str):
        self.canonical.set_fallback(symbol, provider_name)

    def fetch_with_failover(self, symbol: str, timeframe: str = "1d", limit: int = 200) -> Optional[MarketDataRecord]:
        """Fetch market data using failover chain with quality gate."""
        providers = self.canonical.get_all_for(symbol)
        if not providers:
            # Try all registered providers
            providers = list(self.registry.providers.keys())

        last_error = None
        for prov_name in providers:
            if not self.health_manager.is_usable(prov_name):
                continue

            try:
                adapter = self.registry.providers.get(prov_name, {}).get("adapter")
                if adapter is None:
                    logger.warning(f"No adapter for provider {prov_name}")
                    continue

                start_time = time.time()
                record = adapter(symbol, timeframe, limit)
                latency = time.time() - start_time

                if record is not None:
                    # Run quality gate
                    quality_result = self.quality_gate.validate(record)
                    record.quality_status = quality_result

                    if quality_result == QualityGateResult.PASS:
                        self.health_manager.record_success(prov_name, latency)
                        self.canonical.set_canonical(symbol, prov_name)
                        self._add_to_buffer(symbol, record)
                        return record
                    else:
                        logger.warning(f"[{symbol}] {prov_name} quality gate failed: {quality_result.value}")
                        self.health_manager.record_failure(prov_name, f"quality gate: {quality_result.value}", latency)

                else:
                    self.health_manager.record_failure(prov_name, "returned None", latency)

            except Exception as e:
                latency = time.time() - start_time if 'start_time' in dir() else 0
                self.health_manager.record_failure(prov_name, str(e), latency)
                last_error = str(e)

        # All providers failed
        if last_error:
            logger.error(f"[{symbol}] All providers failed. Last error: {last_error}")
        return None

    def _add_to_buffer(self, symbol: str, record: MarketDataRecord):
        """Add record to rolling buffer."""
        self._rolling_buffer[symbol].append(record)
        if len(self._rolling_buffer[symbol]) > self._buffer_max_size:
            self._rolling_buffer[symbol] = self._rolling_buffer[symbol][-self._buffer_max_size:]

    def get_buffer(self, symbol: str) -> list[MarketDataRecord]:
        """Get rolling buffer for a symbol."""
        return self._rolling_buffer.get(symbol, [])

    def get_provider_status(self) -> dict:
        """Get all provider statuses."""
        return self.registry.list_providers()

    def format_provider_status(self, symbol: Optional[str] = None) -> str:
        """Format provider status for logging."""
        summary = self.registry.provider_status_summary(symbol)
        return summary
