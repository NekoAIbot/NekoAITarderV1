import sys
import MetaTrader5 as mt5
from datetime import datetime, timezone, timedelta

if not mt5.initialize():
    sys.exit(1)

cursor = datetime(2010, 11, 9, 23, 59, 59, tzinfo=timezone.utc)
rates = mt5.copy_rates_from("USDJPY", mt5.TIMEFRAME_D1, cursor, 2500)
cnt = len(rates) if rates is not None else 0
print(f"USDJPY D1 before 2010-11-09: {cnt} bars returned.")
if cnt > 0:
    first = datetime.fromtimestamp(rates[0]['time'], tz=timezone.utc)
    last = datetime.fromtimestamp(rates[-1]['time'], tz=timezone.utc)
    print(f"  Range: {first} to {last}")

# And probe older than that
if cnt > 0:
    cursor2 = first - timedelta(seconds=1)
    rates2 = mt5.copy_rates_from("USDJPY", mt5.TIMEFRAME_D1, cursor2, 2500)
    cnt2 = len(rates2) if rates2 is not None else 0
    print(f"USDJPY D1 before {cursor2}: {cnt2} bars returned.")
    if cnt2 > 0:
        first2 = datetime.fromtimestamp(rates2[0]['time'], tz=timezone.utc)
        print(f"  Oldest: {first2}")

mt5.shutdown()
