"""
FLUX V2.1 — Historical Depth Probe for XAUUSD M1 and M5 Older History
"""
import sys
import os
from datetime import datetime, timezone, timedelta
import MetaTrader5 as mt5

def main():
    if not mt5.initialize():
        print(f"FAILED to initialize MT5: {mt5.last_error()}")
        sys.exit(1)

    print(f"Connected to MT5 terminal:")
    print(f"  Server: {mt5.account_info().server}")
    print(f"  Login:  {mt5.account_info().login}")
    print(f"  Build:  {mt5.version()}")

    symbol = "XAUUSD"
    mt5.symbol_select(symbol, True)

    print("\n" + "="*70)
    print("PROBE 1: XAUUSD M1 OLDER HISTORY INVESTIGATION")
    print("="*70)
    current_m1_oldest = datetime(2022, 8, 23, 17, 19, 0, tzinfo=timezone.utc)
    print(f"Current M1 oldest timestamp in acquisition: {current_m1_oldest.isoformat()}")

    # 1. Immediate backward step from cursor
    cursor_1s = current_m1_oldest - timedelta(seconds=1)
    print(f"\n--- Test 1.1: copy_rates_from cursor={cursor_1s.isoformat()} (1000 bars) ---")
    rates = mt5.copy_rates_from(symbol, mt5.TIMEFRAME_M1, cursor_1s, 1000)
    err = mt5.last_error()
    if rates is None or len(rates) == 0:
        print(f"Result: None / 0 bars. Last error: {err}")
    else:
        first_dt = datetime.fromtimestamp(rates[0]['time'], tz=timezone.utc)
        last_dt = datetime.fromtimestamp(rates[-1]['time'], tz=timezone.utc)
        print(f"Result: {len(rates)} bars returned!")
        print(f"  Oldest: {first_dt.isoformat()}")
        print(f"  Newest: {last_dt.isoformat()}")

    # 1.2 Probing specific older dates
    probe_dates_m1 = [
        datetime(2022, 8, 20, 0, 0, tzinfo=timezone.utc),
        datetime(2022, 6, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2022, 1, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2021, 1, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2020, 1, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2018, 1, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2015, 1, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2012, 1, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2011, 1, 3, 0, 0, tzinfo=timezone.utc),
    ]

    for p_dt in probe_dates_m1:
        rates = mt5.copy_rates_from(symbol, mt5.TIMEFRAME_M1, p_dt, 500)
        err = mt5.last_error()
        if rates is None or len(rates) == 0:
            print(f"Probe {p_dt.strftime('%Y-%m-%d')}: 0 bars | err: {err}")
        else:
            first_dt = datetime.fromtimestamp(rates[0]['time'], tz=timezone.utc)
            last_dt = datetime.fromtimestamp(rates[-1]['time'], tz=timezone.utc)
            print(f"Probe {p_dt.strftime('%Y-%m-%d')}: {len(rates)} bars | Oldest: {first_dt.isoformat()} | Newest: {last_dt.isoformat()}")

    # 1.3 Also probe with copy_rates_range around 2022-08-23
    print("\n--- Test 1.3: copy_rates_range around August 2022 ---")
    r_start = datetime(2022, 8, 1, 0, 0, tzinfo=timezone.utc)
    r_end = datetime(2022, 8, 23, 17, 19, 0, tzinfo=timezone.utc)
    rates_range = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_M1, r_start, r_end)
    err = mt5.last_error()
    if rates_range is None or len(rates_range) == 0:
        print(f"Range 2022-08-01 to 2022-08-23 17:19: 0 bars | err: {err}")
    else:
        first_dt = datetime.fromtimestamp(rates_range[0]['time'], tz=timezone.utc)
        last_dt = datetime.fromtimestamp(rates_range[-1]['time'], tz=timezone.utc)
        print(f"Range 2022-08-01 to 2022-08-23: {len(rates_range)} bars | Oldest: {first_dt.isoformat()} | Newest: {last_dt.isoformat()}")

    print("\n" + "="*70)
    print("PROBE 2: XAUUSD M5 OLDER HISTORY INVESTIGATION")
    print("="*70)
    current_m5_oldest = datetime(2012, 7, 30, 7, 40, 0, tzinfo=timezone.utc)
    print(f"Current M5 oldest timestamp in acquisition: {current_m5_oldest.isoformat()}")

    cursor_5s = current_m5_oldest - timedelta(seconds=1)
    print(f"\n--- Test 2.1: copy_rates_from cursor={cursor_5s.isoformat()} (1000 bars) ---")
    rates = mt5.copy_rates_from(symbol, mt5.TIMEFRAME_M5, cursor_5s, 1000)
    err = mt5.last_error()
    if rates is None or len(rates) == 0:
        print(f"Result: None / 0 bars. Last error: {err}")
    else:
        first_dt = datetime.fromtimestamp(rates[0]['time'], tz=timezone.utc)
        last_dt = datetime.fromtimestamp(rates[-1]['time'], tz=timezone.utc)
        print(f"Result: {len(rates)} bars returned!")
        print(f"  Oldest: {first_dt.isoformat()}")
        print(f"  Newest: {last_dt.isoformat()}")

    # 2.2 Probing older dates for M5
    probe_dates_m5 = [
        datetime(2012, 7, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2012, 1, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2011, 6, 1, 0, 0, tzinfo=timezone.utc),
        datetime(2011, 1, 3, 0, 0, tzinfo=timezone.utc),
        datetime(2010, 1, 1, 0, 0, tzinfo=timezone.utc),
    ]

    for p_dt in probe_dates_m5:
        rates = mt5.copy_rates_from(symbol, mt5.TIMEFRAME_M5, p_dt, 500)
        err = mt5.last_error()
        if rates is None or len(rates) == 0:
            print(f"Probe {p_dt.strftime('%Y-%m-%d')}: 0 bars | err: {err}")
        else:
            first_dt = datetime.fromtimestamp(rates[0]['time'], tz=timezone.utc)
            last_dt = datetime.fromtimestamp(rates[-1]['time'], tz=timezone.utc)
            print(f"Probe {p_dt.strftime('%Y-%m-%d')}: {len(rates)} bars | Oldest: {first_dt.isoformat()} | Newest: {last_dt.isoformat()}")

    # 2.3 copy_rates_range for M5 in 2011
    print("\n--- Test 2.3: copy_rates_range for M5 around 2011 ---")
    r_start = datetime(2011, 1, 1, 0, 0, tzinfo=timezone.utc)
    r_end = datetime(2012, 7, 30, 7, 40, 0, tzinfo=timezone.utc)
    rates_range = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_M5, r_start, r_end)
    err = mt5.last_error()
    if rates_range is None or len(rates_range) == 0:
        print(f"Range 2011-01-01 to 2012-07-30: 0 bars | err: {err}")
    else:
        first_dt = datetime.fromtimestamp(rates_range[0]['time'], tz=timezone.utc)
        last_dt = datetime.fromtimestamp(rates_range[-1]['time'], tz=timezone.utc)
        print(f"Range 2011-01-01 to 2012-07-30: {len(rates_range)} bars | Oldest: {first_dt.isoformat()} | Newest: {last_dt.isoformat()}")

    mt5.shutdown()

if __name__ == "__main__":
    main()
