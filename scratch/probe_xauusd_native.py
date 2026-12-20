import datetime
import MetaTrader5 as mt5

TIMEFRAMES = {
    "M1": mt5.TIMEFRAME_M1,
    "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30,
    "H1": mt5.TIMEFRAME_H1,
    "H4": mt5.TIMEFRAME_H4,
    "D1": mt5.TIMEFRAME_D1,
}

def format_ts(epoch):
    return datetime.datetime.fromtimestamp(epoch, tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

def main():
    if not mt5.initialize():
        print("MT5 init failed")
        return

    now = datetime.datetime.now(datetime.timezone.utc)
    print("PROBING NATIVE XAUUSD HISTORICAL LIMITS ACROSS TIMEFRAMES:")
    for name, tf in TIMEFRAMES.items():
        # Test pulling 500k bars or check oldest bar
        rates = mt5.copy_rates_from(sym := "XAUUSD", tf, now, 500000)
        if rates is not None and len(rates) > 0:
            print(f"  {name:4s}: {len(rates):,} bars | Oldest: {format_ts(rates[0]['time'])} | Newest: {format_ts(rates[-1]['time'])}")
        else:
            print(f"  {name:4s}: 0 bars (Error: {mt5.last_error()})")

    mt5.shutdown()

if __name__ == "__main__":
    main()
