import MetaTrader5 as mt5
from datetime import datetime, timezone, timedelta

mt5.initialize()
symbol = "XAUUSD"
cursor = datetime(2022, 8, 23, 17, 18, 59, tzinfo=timezone.utc)
rates1 = mt5.copy_rates_from(symbol, mt5.TIMEFRAME_M1, cursor, 1000)
cursor2 = datetime.fromtimestamp(rates1[0]['time'], tz=timezone.utc) - timedelta(seconds=1)
rates2 = mt5.copy_rates_from(symbol, mt5.TIMEFRAME_M1, cursor2, 1000)

print(f"Batch 2: {datetime.fromtimestamp(rates2[0]['time'], tz=timezone.utc)} to {datetime.fromtimestamp(rates2[-1]['time'], tz=timezone.utc)}")
print(f"Batch 1: {datetime.fromtimestamp(rates1[0]['time'], tz=timezone.utc)} to {datetime.fromtimestamp(rates1[-1]['time'], tz=timezone.utc)}")
print("Ascending check: rates2[-1]['time'] < rates1[0]['time']?", rates2[-1]['time'] < rates1[0]['time'])
mt5.shutdown()
