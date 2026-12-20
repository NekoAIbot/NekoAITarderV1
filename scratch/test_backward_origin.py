"""
Check total accessible M1 and M5 history back to origin
"""
import sys
import os
import time
from datetime import datetime, timezone, timedelta
import MetaTrader5 as mt5

def test_m1_origin():
    symbol = "XAUUSD"
    cursor = datetime(2022, 8, 23, 17, 18, 59, tzinfo=timezone.utc)
    batch_size = 100000
    total_bars = 0
    batch_idx = 0
    t0 = time.time()
    oldest_dt = cursor

    print(f"Paging M1 backwards from {cursor.isoformat()} with batch_size={batch_size}...")
    while True:
        batch_idx += 1
        rates = mt5.copy_rates_from(symbol, mt5.TIMEFRAME_M1, cursor, batch_size)
        if rates is None or len(rates) == 0:
            print(f"Batch {batch_idx}: 0 bars returned. Broker limit reached!")
            break
        total_bars += len(rates)
        oldest_dt = datetime.fromtimestamp(rates[0]['time'], tz=timezone.utc)
        newest_dt = datetime.fromtimestamp(rates[-1]['time'], tz=timezone.utc)
        if batch_idx % 5 == 0 or len(rates) < batch_size:
            print(f"Batch {batch_idx:3d}: {len(rates):,} bars | Oldest: {oldest_dt.isoformat()} | Cumulative: {total_bars:,}")
        if len(rates) < batch_size:
            print(f"Reached origin! Oldest M1 bar: {oldest_dt.isoformat()} (Total older bars: {total_bars:,})")
            break
        cursor = oldest_dt - timedelta(seconds=1)

    print(f"M1 Paging done in {time.time()-t0:.2f}s. Total older bars: {total_bars:,}")
    return total_bars, oldest_dt

def test_m5_origin():
    symbol = "XAUUSD"
    cursor = datetime(2012, 7, 30, 7, 39, 59, tzinfo=timezone.utc)
    batch_size = 50000
    total_bars = 0
    batch_idx = 0
    t0 = time.time()
    oldest_dt = cursor

    print(f"\nPaging M5 backwards from {cursor.isoformat()} with batch_size={batch_size}...")
    while True:
        batch_idx += 1
        rates = mt5.copy_rates_from(symbol, mt5.TIMEFRAME_M5, cursor, batch_size)
        if rates is None or len(rates) == 0:
            print(f"Batch {batch_idx}: 0 bars returned. Broker limit reached!")
            break
        total_bars += len(rates)
        oldest_dt = datetime.fromtimestamp(rates[0]['time'], tz=timezone.utc)
        newest_dt = datetime.fromtimestamp(rates[-1]['time'], tz=timezone.utc)
        print(f"Batch {batch_idx:3d}: {len(rates):,} bars | Oldest: {oldest_dt.isoformat()} | Cumulative: {total_bars:,}")
        if len(rates) < batch_size:
            print(f"Reached origin! Oldest M5 bar: {oldest_dt.isoformat()} (Total older bars: {total_bars:,})")
            break
        cursor = oldest_dt - timedelta(seconds=1)

    print(f"M5 Paging done in {time.time()-t0:.2f}s. Total older bars: {total_bars:,}")
    return total_bars, oldest_dt

def main():
    if not mt5.initialize():
        print(f"FAILED MT5 init: {mt5.last_error()}")
        return
    mt5.symbol_select("XAUUSD", True)
    test_m5_origin()
    test_m1_origin()
    mt5.shutdown()

if __name__ == "__main__":
    main()
