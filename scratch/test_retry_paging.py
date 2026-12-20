import sys
import time
from datetime import datetime, timezone, timedelta
import MetaTrader5 as mt5

if not mt5.initialize():
    print("Failed to initialize MT5")
    sys.exit(1)

symbol = "EURUSD"
tf = mt5.TIMEFRAME_M1
cursor = datetime(2009, 8, 11, 21, 5, 0, tzinfo=timezone.utc)

print(f"Testing deep paging backwards for {symbol} M1 from {cursor}...")

for attempt in range(10):
    rates = mt5.copy_rates_from(symbol, tf, cursor, 50000)
    err = mt5.last_error()
    count = len(rates) if rates is not None else 0
    print(f"Call {attempt+1}: count={count}, err={err}")
    if count > 0:
        oldest = datetime.fromtimestamp(rates[0]['time'], tz=timezone.utc)
        newest = datetime.fromtimestamp(rates[-1]['time'], tz=timezone.utc)
        print(f"  Range: {oldest} to {newest}")
        cursor = oldest - timedelta(seconds=1)
    else:
        print("  0 bars returned, sleeping 2s to allow terminal broker sync...")
        time.sleep(2)

mt5.shutdown()
