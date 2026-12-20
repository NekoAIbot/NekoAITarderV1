import datetime
import MetaTrader5 as mt5

SYMBOLS = ["XAUUSD", "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"]

def format_ts(epoch):
    if epoch is None or epoch == 0:
        return "N/A"
    return datetime.datetime.fromtimestamp(epoch, tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

def main():
    if not mt5.initialize():
        print("MT5 init failed")
        return

    print("SEARCHING FOR EARLIEST M1 BARS ON DERIV SERVER:")
    
    # Check years 2024, 2023, 2022, 2021, 2020
    test_dates = [
        ("2026-01-01", datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)),
        ("2025-01-01", datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc)),
        ("2024-01-01", datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc)),
        ("2023-01-01", datetime.datetime(2023, 1, 1, tzinfo=datetime.timezone.utc)),
        ("2022-01-01", datetime.datetime(2022, 1, 1, tzinfo=datetime.timezone.utc)),
        ("2021-01-01", datetime.datetime(2021, 1, 1, tzinfo=datetime.timezone.utc)),
    ]

    for sym in SYMBOLS:
        print(f"\n--- {sym} ---")
        earliest_found = None
        for label, dt in test_dates:
            dt_end = dt + datetime.timedelta(days=7)
            rates = mt5.copy_rates_range(sym, mt5.TIMEFRAME_M1, dt, dt_end)
            if rates is not None and len(rates) > 0:
                print(f"  {label}: AVAILABLE ({len(rates):,} bars, first: {format_ts(rates[0]['time'])})")
                earliest_found = label
            else:
                print(f"  {label}: Not available (0 bars)")
                
    mt5.shutdown()

if __name__ == "__main__":
    main()
