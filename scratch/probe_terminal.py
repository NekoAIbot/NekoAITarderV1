import os
import sys
import time
from datetime import datetime, timezone, timedelta
import MetaTrader5 as mt5

if not mt5.initialize():
    print(f"FAILED MT5 init: {mt5.last_error()}")
    sys.exit(1)

print("MT5 Version:", mt5.version())
term = mt5.terminal_info()
print("Terminal connected:", term.connected)
print("Terminal maxbars:", term.maxbars)
print("Terminal trade_allowed:", term.trade_allowed)
print("Data path:", term.data_path)

acc = mt5.account_info()
print(f"Account: {acc.login} on {acc.server}")

# Test EURUSD M1 origin check
print("\n--- EURUSD M1 ORIGIN PROBE ---")
cur_oldest = datetime(2009, 8, 11, 21, 5, 0, tzinfo=timezone.utc)
rates = mt5.copy_rates_from("EURUSD", mt5.TIMEFRAME_M1, cur_oldest - timedelta(seconds=1), 1000)
print(f"Querying EURUSD M1 before {cur_oldest}: result length = {0 if rates is None else len(rates)}")
if rates is not None and len(rates) > 0:
    print(f"Older bars found! Oldest: {datetime.fromtimestamp(rates[0]['time'], tz=timezone.utc)}")
else:
    print("No older bars found. Broker history genuinely stops at 2009-08-11 21:05:00 UTC.")

# Test GBPUSD M1 origin probe
print("\n--- GBPUSD M1 ORIGIN PROBE ---")
gbp_oldest = datetime(2010, 9, 14, 12, 8, 0, tzinfo=timezone.utc)
rates_gbp = mt5.copy_rates_from("GBPUSD", mt5.TIMEFRAME_M1, gbp_oldest - timedelta(seconds=1), 1000)
print(f"Querying GBPUSD M1 before {gbp_oldest}: result length = {0 if rates_gbp is None else len(rates_gbp)}")
if rates_gbp is not None and len(rates_gbp) > 0:
    print(f"Older bars found! Oldest: {datetime.fromtimestamp(rates_gbp[0]['time'], tz=timezone.utc)}")
else:
    print("No older bars found. Broker history genuinely stops at 2010-09-14 12:08:00 UTC.")

# Test batch size performance and latency
print("\n--- BENCHMARK RETRIEVAL SPEED & BATCH SIZES ---")
for bs in [50000, 100000, 200000]:
    t0 = time.time()
    r = mt5.copy_rates_from("GBPUSD", mt5.TIMEFRAME_M5, datetime.now(timezone.utc), bs)
    t1 = time.time()
    n = len(r) if r is not None else 0
    dt = t1 - t0
    rate = n / dt if dt > 0 else 0
    print(f"Batch size {bs:6d}: got {n:6d} bars in {dt:.3f}s ({rate:,.0f} bars/s)")

mt5.shutdown()
