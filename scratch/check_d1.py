import sys
from datetime import datetime, timezone
import MetaTrader5 as mt5

if not mt5.initialize():
    print("MT5 init failed:", mt5.last_error(), flush=True)
    sys.exit(1)

print("MT5 init OK", flush=True)
mt5.symbol_select("EURUSD", True)
now_utc = datetime.now(timezone.utc)
print(f"now_utc: {now_utc.isoformat()}", flush=True)

rates = mt5.copy_rates_from("EURUSD", mt5.TIMEFRAME_D1, now_utc, 1000)
err = mt5.last_error()
print(f"rates 1000: {len(rates) if rates is not None else 'None'}, err: {err}", flush=True)
if rates is not None and len(rates) > 0:
    print(f"oldest: {datetime.fromtimestamp(rates[0]['time'], tz=timezone.utc)} | newest: {datetime.fromtimestamp(rates[-1]['time'], tz=timezone.utc)}", flush=True)

rates_pos = mt5.copy_rates_from_pos("EURUSD", mt5.TIMEFRAME_D1, 0, 1000)
print(f"rates_pos: {len(rates_pos) if rates_pos is not None else 'None'}", flush=True)

mt5.shutdown()
