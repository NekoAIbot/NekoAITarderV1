import sys
import MetaTrader5 as mt5
from datetime import datetime, timezone, timedelta

if not mt5.initialize():
    print("MT5 init failed")
    sys.exit(1)

sym = "USDJPY"
mt5.symbol_select(sym, True)
cursor = datetime(2018, 11, 18, 23, 59, 59, tzinfo=timezone.utc)
rates = mt5.copy_rates_from(sym, mt5.TIMEFRAME_D1, cursor, 2500)
cnt = len(rates) if rates is not None else 0
print(f"USDJPY D1 query before {cursor} with batch_size=2500: {cnt} bars returned.")
if cnt > 0:
    first = datetime.fromtimestamp(rates[0]['time'], tz=timezone.utc)
    last = datetime.fromtimestamp(rates[-1]['time'], tz=timezone.utc)
    print(f"  Range: {first} to {last}")

# Test with smaller batch sizes e.g. 1000, 500
for bs in [1000, 500, 100]:
    r = mt5.copy_rates_from(sym, mt5.TIMEFRAME_D1, cursor, bs)
    c = len(r) if r is not None else 0
    print(f"USDJPY D1 query before {cursor} with batch_size={bs}: {c} bars returned.")
    if c > 0:
        f = datetime.fromtimestamp(r[0]['time'], tz=timezone.utc)
        print(f"  Oldest: {f}")

# Also test copy_rates_range back to 1990
r_rng = mt5.copy_rates_range(sym, mt5.TIMEFRAME_D1, datetime(1990, 1, 1, tzinfo=timezone.utc), cursor)
c_rng = len(r_rng) if r_rng is not None else 0
print(f"USDJPY D1 copy_rates_range(1990, 2018): {c_rng} bars returned.")
if c_rng > 0:
    print(f"  Oldest from range: {datetime.fromtimestamp(r_rng[0]['time'], tz=timezone.utc)}")

mt5.shutdown()
