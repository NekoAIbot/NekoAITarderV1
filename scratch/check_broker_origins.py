import sys
import time
from datetime import datetime, timezone, timedelta
import MetaTrader5 as mt5

if not mt5.initialize():
    print("Failed to initialize MT5")
    sys.exit(1)

symbols = ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"]

print("FINDING BROKER SERVER ORIGIN FOR ALL 5 FX PAIRS (D1, H1, M1):")
for sym in symbols:
    mt5.symbol_select(sym, True)
    # Check D1 origin
    r_d1 = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_D1, 0, 50000)
    d1_cnt = len(r_d1) if r_d1 is not None else 0
    d1_oldest = datetime.fromtimestamp(r_d1[0]['time'], tz=timezone.utc).strftime("%Y-%m-%d") if d1_cnt > 0 else "None"
    
    # Check H1 origin
    r_h1 = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_H1, 0, 500000)
    h1_cnt = len(r_h1) if r_h1 is not None else 0
    h1_oldest = datetime.fromtimestamp(r_h1[0]['time'], tz=timezone.utc).strftime("%Y-%m-%d %H:%M") if h1_cnt > 0 else "None"

    # Check M1 origin using copy_rates_range from year 2000
    r_m1 = mt5.copy_rates_range(sym, mt5.TIMEFRAME_M1, datetime(2000, 1, 1, tzinfo=timezone.utc), datetime(2008, 1, 1, tzinfo=timezone.utc))
    m1_early = len(r_m1) if r_m1 is not None else 0
    
    # Let's check when M1 actually starts
    cursor = datetime(2026, 11, 20, 22, 0, 0, tzinfo=timezone.utc)
    # Binary search or coarse step back in years for M1
    for yr in range(2002, 2015):
        r_test = mt5.copy_rates_range(sym, mt5.TIMEFRAME_M1, datetime(yr, 1, 1, tzinfo=timezone.utc), datetime(yr, 1, 10, tzinfo=timezone.utc))
        cnt = len(r_test) if r_test is not None else 0
        if cnt > 0:
            first_m1_yr = yr
            break
    else:
        first_m1_yr = "Unknown"

    print(f"[{sym}] D1 oldest: {d1_oldest} ({d1_cnt} bars) | H1 oldest: {h1_oldest} ({h1_cnt} bars) | M1 starts around: {first_m1_yr}")

mt5.shutdown()
