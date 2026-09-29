#!/usr/bin/env python3
"""Test the market data bus with real provider adapters."""
import sys
sys.path.insert(0, '/data/data/com.termux/files/home/NekoAITarderV1')

from app.market_data_bus import (
    MarketDataBus,
    ProviderRegistry,
    MarketDataRecord,
    DataSourceTier,
    ProviderHealth,
    QualityGateResult,
    ProviderCapabilities,
)

from app.market_data_adapters import (
    yfinance_adapter,
    twelvedata_adapter,
    alphavantage_adapter,
    register_default_providers,
    verify_provider_adapter,
    ADAPTER_MAP,
)

# ── Build the bus ─────────────────────────────────────────────────────────────
bus = MarketDataBus()
register_default_providers(bus)

print("=" * 60)
print("FLUX MARKET DATA BUS INTEGRATION TEST")
print("=" * 60)
print()

# ── 1. List registered providers ──────────────────────────────────────────────
print("Registered providers:")
for name, info in bus.registry.list_providers().items():
    caps = info["capabilities"]
    print(f"  {name:15s} tier={info['tier']:25s} "
          f"realtime={caps['realtime']} historical={caps['historical']} "
          f"ohlc={caps['ohlc']} auth={caps['auth_required']}")
print()

# ── 2. Verify each provider ───────────────────────────────────────────────────
print("Provider verification:")
for name in bus.registry.providers.keys():
    result = verify_provider_adapter(name, symbol="EURUSD", timeframe="1d")
    status_icon = {
        "VERIFIED": "OK",
        "PARTIALLY_VERIFIED": "DEG",
        "FAILED_TEST": "FAIL",
        "NO_ADAPTER": "ERR",
        "DOCUMENTED_ONLY": "DOC",
        "UNAVAILABLE": "OFF",
    }.get(result["status"], "?")
    print(f"  {status_icon} {name:15s} status={result['status']:20s} "
          f"close={result.get('close', 'N/A')} quality={result.get('quality_status', 'N/A')}")
    if result.get("quality_notes"):
        print(f"    notes: {result['quality_notes']}")
print()

# ── 3. Fetch with failover ────────────────────────────────────────────────────
print("Fetching EURUSD with failover chain:")
record = bus.fetch_with_failover("EURUSD", timeframe="1d", limit=200)

if record:
    print(f"  SUCCESS from {record.source} (tier={record.source_tier.value})")
    print(f"  canonical_symbol: {record.canonical_symbol}")
    print(f"  source_symbol: {record.source_symbol}")
    print(f"  timestamp: {record.timestamp}")
    print(f"  close: {record.close}")
    print(f"  open: {record.open}, high: {record.high}, low: {record.low}")
    print(f"  volume: {record.volume}")
    print(f"  quality: {record.quality_status.value}")
else:
    print("  FAILED: No provider returned valid data")
print()

# ── 4. Cross-source comparison ────────────────────────────────────────────────
print("Cross-source comparison (raw adapter results):")
for name in ["yfinance", "twelvedata", "alphavantage"]:
    adapter = ADAPTER_MAP.get(name)
    if adapter:
        try:
            rec = adapter("EURUSD", "1d", 200)
            if rec:
                print(f"  {name:15s} close={rec.close:.6f} "
                      f"ts={rec.timestamp} source={rec.source_symbol} "
                      f"tier={rec.source_tier.value}")
            else:
                print(f"  {name:15s} returned None")
        except Exception as e:
            print(f"  {name:15s} ERROR: {e}")

print()
print("=" * 60)
print("BUS STATE")
print("=" * 60)
print(f"Canonical sources: {dict(bus.canonical.canonical)}")
print(f"Fallback sources: {dict(bus.canonical.fallback)}")
print(f"Buffer size EURUSD: {len(bus.get_buffer('EURUSD'))}")
print(f"Provider status: {bus.provider_status_summary('EURUSD')}")
