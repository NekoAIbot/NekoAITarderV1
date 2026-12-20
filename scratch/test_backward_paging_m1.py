"""
Test backward paging speed and boundaries for XAUUSD M1
"""
import sys
import os
import time
from datetime import datetime, timezone, timedelta
import MetaTrader5 as mt5

def main():
    if not mt5.initialize():
        print(f"FAILED MT5 init: {mt5.last_error()}")
        return

    symbol = "XAUUSD"
    mt5.symbol_select(symbol, True)
    cursor = datetime(2022, 8, 23, 17, 18, 59, tzinfo=timezone.utc)
    batch_size = 50000
    total_bars = 0
    t0 = time.time()

    print(f"Testing 3 backward batches of {batch_size} from {cursor.isoformat()}...")
    for b in range(1, 4):
        t_start = time.time()
        rates = mt5.copy_rates_from(symbol, mt5.TIMEFRAME_M1, cursor, batch_size)
        elapsed = time.time() - t_start
        if rates is None or len(rates) == 0:
            print(f"Batch {b}: 0 bars, error={mt5.last_error()}")
            break
        total_bars += len(rates)
        oldest_dt = datetime.fromtimestamp(rates[0]['time'], tz=timezone.utc)
        newest_dt = datetime.fromtimestamp(rates[-1]['time'], tz=timezone.utc)
        print(f"Batch {b}: {len(rates)} bars in {elapsed:.2f}s | Oldest: {oldest_dt.isoformat()} | Newest: {newest_dt.isoformat()}")
        cursor = oldest_dt - timedelta(seconds=1)

    print(f"Total bars in 3 test batches: {total_bars} in {time.time()-t0:.2f}s")
    mt5.shutdown()

if __name__ == "__main__":
    main()
