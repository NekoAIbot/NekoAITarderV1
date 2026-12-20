import sys
import time
from datetime import datetime, timezone, timedelta
import MetaTrader5 as mt5

if not mt5.initialize():
    print("MT5 init failed")
    sys.exit(1)

cursor = datetime(2010, 9, 14, 12, 8, 0, tzinfo=timezone.utc)
rates = mt5.copy_rates_from("GBPUSD", mt5.TIMEFRAME_M1, cursor - timedelta(seconds=1), 1000)
count = len(rates) if rates is not None else 0
print(f"GBPUSD M1 before {cursor}: {count} bars returned.")
if count > 0:
    print(f"  Oldest: {datetime.fromtimestamp(rates[0]['time'], tz=timezone.utc)}")

mt5.shutdown()
