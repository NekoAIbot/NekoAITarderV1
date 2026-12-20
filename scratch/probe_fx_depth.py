import MetaTrader5 as mt5
from datetime import datetime, timezone

def probe_fx():
    if not mt5.initialize():
        print("Failed to initialize MT5")
        return

    fx_symbols = ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"]
    probe_date = datetime(2011, 1, 3, 0, 0, tzinfo=timezone.utc)

    print("Probing FX depth at 2011-01-03...")
    for sym in fx_symbols:
        mt5.symbol_select(sym, True)
        rates_d1 = mt5.copy_rates_from(sym, mt5.TIMEFRAME_D1, datetime.now(timezone.utc), 10000)
        oldest_d1 = datetime.fromtimestamp(rates_d1[0]['time'], tz=timezone.utc) if rates_d1 is not None and len(rates_d1) > 0 else None
        d1_bars = len(rates_d1) if rates_d1 is not None else 0

        rates_m1_probe = mt5.copy_rates_from(sym, mt5.TIMEFRAME_M1, probe_date, 100)
        oldest_m1 = datetime.fromtimestamp(rates_m1_probe[0]['time'], tz=timezone.utc) if rates_m1_probe is not None and len(rates_m1_probe) > 0 else None
        
        print(f"{sym:6s} | D1 Oldest: {oldest_d1} ({d1_bars:,} bars) | M1 at 2011: {oldest_m1}")

    mt5.shutdown()

if __name__ == "__main__":
    probe_fx()
