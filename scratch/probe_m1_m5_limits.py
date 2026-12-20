import datetime
import MetaTrader5 as mt5

def format_ts(epoch):
    return datetime.datetime.fromtimestamp(epoch, tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

def probe_tf(sym, tf, name):
    print(f"\n--- Probing depth for {name} ---")
    current_time = datetime.datetime.now(datetime.timezone.utc)
    total_bars = 0
    batch_size = 100000
    oldest_dt = None

    while True:
        rates = mt5.copy_rates_from(sym, tf, current_time, batch_size)
        if rates is None or len(rates) == 0:
            print(f"[{name}] Finished: No more bars returned at cursor {current_time}.")
            break

        total_bars += len(rates)
        oldest_ts = int(rates[0]["time"])
        oldest_dt = datetime.datetime.fromtimestamp(oldest_ts, tz=datetime.timezone.utc)
        print(f"[{name}] Fetched batch of {len(rates):,} bars. Oldest: {format_ts(oldest_ts)}. Cumulative: {total_bars:,}")

        if len(rates) < batch_size:
            print(f"[{name}] Reached absolute broker history limit ({len(rates)} < {batch_size}).")
            break

        current_time = oldest_dt - datetime.timedelta(seconds=1)

    print(f"[{name}] RESULT: Total {total_bars:,} bars, Oldest: {oldest_dt}")

def main():
    if not mt5.initialize():
        print("Init failed")
        return

    probe_tf("XAUUSD", mt5.TIMEFRAME_M5, "M5")
    probe_tf("XAUUSD", mt5.TIMEFRAME_M1, "M1")
    mt5.shutdown()

if __name__ == "__main__":
    main()
