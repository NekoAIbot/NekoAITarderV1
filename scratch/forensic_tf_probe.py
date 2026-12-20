import sys
import MetaTrader5 as mt5
from datetime import datetime, timezone, timedelta

if not mt5.initialize():
    print("MT5 init failed")
    sys.exit(1)

# Pairs and timeframes with suspiciously round counts (N - 1)
probes = [
    ("GBPUSD", mt5.TIMEFRAME_M5, "M5", datetime(2025, 7, 21, 13, 50, 0, tzinfo=timezone.utc)),
    ("GBPUSD", mt5.TIMEFRAME_M15, "M15", datetime(2022, 11, 15, 19, 45, 0, tzinfo=timezone.utc)),
    ("GBPUSD", mt5.TIMEFRAME_M30, "M30", datetime(2022, 11, 15, 20, 30, 0, tzinfo=timezone.utc)),
    ("GBPUSD", mt5.TIMEFRAME_H1, "H1", datetime(2018, 11, 7, 2, 0, 0, tzinfo=timezone.utc)),
    ("GBPUSD", mt5.TIMEFRAME_H4, "H4", datetime(2011, 5, 3, 12, 0, 0, tzinfo=timezone.utc)),
    ("AUDUSD", mt5.TIMEFRAME_M5, "M5", datetime(2025, 7, 21, 13, 50, 0, tzinfo=timezone.utc)),
    ("AUDUSD", mt5.TIMEFRAME_M15, "M15", datetime(2022, 11, 15, 20, 0, 0, tzinfo=timezone.utc)),
    ("AUDUSD", mt5.TIMEFRAME_M30, "M30", datetime(2022, 11, 15, 21, 0, 0, tzinfo=timezone.utc)),
    ("AUDUSD", mt5.TIMEFRAME_H1, "H1", datetime(2018, 11, 7, 2, 0, 0, tzinfo=timezone.utc)),
    ("AUDUSD", mt5.TIMEFRAME_H4, "H4", datetime(2011, 5, 3, 16, 0, 0, tzinfo=timezone.utc)),
    ("USDCHF", mt5.TIMEFRAME_M30, "M30", datetime(2022, 11, 16, 1, 30, 0, tzinfo=timezone.utc)),
    ("USDCHF", mt5.TIMEFRAME_H1, "H1", datetime(2018, 11, 7, 8, 0, 0, tzinfo=timezone.utc)),
    ("USDCHF", mt5.TIMEFRAME_H4, "H4", datetime(2011, 5, 4, 0, 0, 0, tzinfo=timezone.utc)),
    ("USDJPY", mt5.TIMEFRAME_M5, "M5", datetime(2025, 7, 21, 18, 30, 0, tzinfo=timezone.utc)),
    ("USDJPY", mt5.TIMEFRAME_M15, "M15", datetime(2022, 11, 16, 0, 15, 0, tzinfo=timezone.utc)),
    ("USDJPY", mt5.TIMEFRAME_M30, "M30", datetime(2022, 11, 16, 1, 0, 0, tzinfo=timezone.utc)),
    ("USDJPY", mt5.TIMEFRAME_H1, "H1", datetime(2018, 11, 7, 8, 0, 0, tzinfo=timezone.utc)),
    ("USDJPY", mt5.TIMEFRAME_H4, "H4", datetime(2011, 5, 4, 16, 0, 0, tzinfo=timezone.utc)),
]

print(f"{'Symbol':7s} | {'TF':4s} | {'Dataset Oldest UTC':25s} | {'Probe Older Result'}")
print("-" * 80)
for sym, tf_enum, tf_name, oldest_dt in probes:
    mt5.symbol_select(sym, True)
    cursor = oldest_dt - timedelta(seconds=1)
    rates = mt5.copy_rates_from(sym, tf_enum, cursor, 500)
    cnt = len(rates) if rates is not None else 0
    if cnt > 0:
        found_oldest = datetime.fromtimestamp(rates[0]['time'], tz=timezone.utc).isoformat()
        res_str = f"OLDER BARS EXIST ({cnt} bars found, oldest {found_oldest})"
    else:
        res_str = f"GENUINE ORIGIN (0 bars returned before {cursor})"
    print(f"{sym:7s} | {tf_name:4s} | {oldest_dt.isoformat():25s} | {res_str}")

mt5.shutdown()
