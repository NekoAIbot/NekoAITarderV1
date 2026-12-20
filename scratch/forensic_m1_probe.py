import sys
import os
import MetaTrader5 as mt5
from datetime import datetime, timezone, timedelta

if not mt5.initialize():
    print("MT5 initialization failed:", mt5.last_error())
    sys.exit(1)

print("=" * 80)
print("FORENSIC PROBE: AUDUSD AND USDJPY M1 TRUE DEPTH")
print("=" * 80)

# Check AUDUSD M1 depth
sym = "AUDUSD"
mt5.symbol_select(sym, True)
print(f"\n--- Probing {sym} M1 History Older than 2026-05-12 ---")
# Current oldest in dataset is 2026-05-12 07:09:00 UTC
probe_dates = [
    datetime(2026, 5, 12, 7, 0, 0, tzinfo=timezone.utc),
    datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
    datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
    datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
    datetime(2023, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
    datetime(2022, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
    datetime(2020, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
    datetime(2015, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
    datetime(2010, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
]

for dt in probe_dates:
    rates = mt5.copy_rates_from(sym, mt5.TIMEFRAME_M1, dt, 1000)
    cnt = len(rates) if rates is not None else 0
    err = mt5.last_error()
    if cnt > 0:
        first = datetime.fromtimestamp(rates[0]['time'], tz=timezone.utc)
        last = datetime.fromtimestamp(rates[-1]['time'], tz=timezone.utc)
        print(f"Probe from {dt.strftime('%Y-%m-%d %H:%M')}: GOT {cnt} bars! Range: {first} to {last} | err={err}")
    else:
        print(f"Probe from {dt.strftime('%Y-%m-%d %H:%M')}: 0 bars | err={err}")

# Check USDJPY M1 depth
sym = "USDJPY"
mt5.symbol_select(sym, True)
print(f"\n--- Probing {sym} M1 History Older than 2026-05-12 ---")
for dt in probe_dates:
    rates = mt5.copy_rates_from(sym, mt5.TIMEFRAME_M1, dt, 1000)
    cnt = len(rates) if rates is not None else 0
    err = mt5.last_error()
    if cnt > 0:
        first = datetime.fromtimestamp(rates[0]['time'], tz=timezone.utc)
        last = datetime.fromtimestamp(rates[-1]['time'], tz=timezone.utc)
        print(f"Probe from {dt.strftime('%Y-%m-%d %H:%M')}: GOT {cnt} bars! Range: {first} to {last} | err={err}")
    else:
        print(f"Probe from {dt.strftime('%Y-%m-%d %H:%M')}: 0 bars | err={err}")

mt5.shutdown()
