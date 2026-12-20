import MetaTrader5 as mt5
from datetime import datetime, timezone

mt5.initialize()
sym = "EURUSD"
now_utc = datetime.now(timezone.utc)
rates = mt5.copy_rates_from(sym, mt5.TIMEFRAME_D1, now_utc, 10000)
err = mt5.last_error()
print(f"copy_rates_from 10000 bars: {len(rates) if rates is not None else None}, err: {err}")

rates_pos = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_D1, 0, 10000)
err_pos = mt5.last_error()
print(f"copy_rates_from_pos 10000 bars: {len(rates_pos) if rates_pos is not None else None}, err: {err_pos}")

rates_5000 = mt5.copy_rates_from(sym, mt5.TIMEFRAME_D1, now_utc, 5000)
print(f"copy_rates_from 5000 bars: {len(rates_5000) if rates_5000 is not None else None}, err: {mt5.last_error()}")
mt5.shutdown()
