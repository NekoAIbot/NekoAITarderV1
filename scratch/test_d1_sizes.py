import MetaTrader5 as mt5
from datetime import datetime, timezone

mt5.initialize()
now_utc = datetime.now(timezone.utc)
rates = mt5.copy_rates_from("EURUSD", mt5.TIMEFRAME_D1, now_utc, 5000)
print(f"D1 5000: {len(rates) if rates is not None else None}, err: {mt5.last_error()}", flush=True)

rates2 = mt5.copy_rates_from("EURUSD", mt5.TIMEFRAME_D1, now_utc, 2500)
print(f"D1 2500: {len(rates2) if rates2 is not None else None}, err: {mt5.last_error()}", flush=True)
mt5.shutdown()
