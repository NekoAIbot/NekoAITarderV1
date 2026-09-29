#!/usr/bin/env python3
"""Verify all providers and produce a scorecard."""
import sys
sys.path.insert(0, '/data/data/com.termux/files/home/NekoAITarderV1')

from app.market_data_bus import MarketDataBus
from app.market_data_adapters import register_default_providers, verify_provider_adapter

bus = MarketDataBus()
register_default_providers(bus)

print("=" * 60)
print("FLUX MARKET DATA PROVIDER VERIFICATION")
print("=" * 60)
print()

scorecard = {}
for name in bus.registry.providers.keys():
    result = verify_provider_adapter(name, symbol="EURUSD", timeframe="1d")
    scorecard[name] = result
    status_icon = {
        "VERIFIED": "OK",
        "PARTIALLY_VERIFIED": "DEG",
        "FAILED_TEST": "FAIL",
        "NO_ADAPTER": "ERR",
        "DOCUMENTED_ONLY": "DOC",
        "UNAVAILABLE": "OFF",
    }.get(result["status"], "?")
    print(f"{status_icon} {name}")
    print(f"   Status: {result['status']}")
    print(f"   Source: {result.get('source', 'N/A')} (tier={result.get('source_tier', 'N/A')})")
    print(f"   Close: {result.get('close', 'N/A')}")
    print(f"   Quality: {result.get('quality_status', 'N/A')}")
    if result.get('quality_notes'):
        print(f"   Notes: {result['quality_notes']}")
    print()

# Save scorecard
import json
path = '/data/data/com.termux/files/home/NekoAITarderV1/models/provider_scorecard.json'
with open(path, 'w') as f:
    json.dump(scorecard, f, indent=2, default=str)
print(f"Scorecard saved to: {path}")
print()
print("=" * 60)
print("CROSS-SOURCE COMPARISON (EURUSD)")
print("=" * 60)

# Fetch from all providers for comparison
for name in ["yfinance", "twelvedata", "alphavantage"]:
    try:
        from app.market_data_adapters import ADAPTER_MAP
        adapter = ADAPTER_MAP.get(name)
        if adapter:
            rec = adapter("EURUSD", "1d", 200)
            if rec:
                print(f"{name:15s} close={rec.close:.6f} ts={rec.timestamp.isoformat() if rec.timestamp else 'N/A'} source={rec.source_symbol}")
    except Exception as e:
        print(f"{name:15s} ERROR: {e}")
