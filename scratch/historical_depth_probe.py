import datetime
import hashlib
import json
import os
import sys
import MetaTrader5 as mt5

SYMBOLS = ["XAUUSD", "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"]

def format_ts(epoch):
    if epoch is None or epoch == 0:
        return "N/A"
    return datetime.datetime.fromtimestamp(epoch, tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

def main():
    print("=" * 70)
    print("FLUX V2 - CONTROLLED MT5 HISTORICAL-DEPTH EXPANSION PROBE")
    print("=" * 70)

    if not mt5.initialize():
        print(f"ERROR: mt5.initialize() failed: {mt5.last_error()}")
        sys.exit(1)

    t_info = mt5.terminal_info()
    a_info = mt5.account_info()

    print(f"Terminal Connected: {t_info.connected}")
    print(f"Terminal Trade Allowed: {t_info.trade_allowed}")
    print(f"Terminal Build: {t_info.build}")
    print(f"Terminal MaxBars: {t_info.maxbars}")
    print(f"Account Server: {a_info.server}")
    print(f"Account Login: {a_info.login}")
    print(f"Account Trade Mode: {a_info.trade_mode}")
    print("-" * 70)

    # 1. Verify symbol availability
    print("INSTRUMENT AVAILABILITY CHECK:")
    for sym in SYMBOLS:
        info = mt5.symbol_info(sym)
        if info is None:
            print(f"  {sym}: NOT FOUND")
            continue
        if not info.visible:
            mt5.symbol_select(sym, True)
            info = mt5.symbol_info(sym)
        print(f"  {sym:7s} | Visible: {info.visible} | Digits: {info.digits} | Spread: {info.spread} | Select: {info.select}")

    print("-" * 70)
    print("M1 HISTORICAL DEPTH PROBE:")
    print("Testing copy_rates_from with counts: 100,000 -> 150,000 -> 250,000 -> 500,000 bars...")

    results = {}
    now = datetime.datetime.now(datetime.timezone.utc)

    for sym in SYMBOLS:
        print(f"\n--- Probing {sym} ---")
        results[sym] = {}
        
        # Test 1: copy_rates_from with 150,000 bars
        rates_150k = mt5.copy_rates_from(sym, mt5.TIMEFRAME_M1, now, 150000)
        err_150k = mt5.last_error()
        if rates_150k is not None and len(rates_150k) > 0:
            count = len(rates_150k)
            first_ts = rates_150k[0]['time']
            last_ts = rates_150k[-1]['time']
            results[sym]["150k_count"] = count
            results[sym]["150k_first"] = format_ts(first_ts)
            results[sym]["150k_last"] = format_ts(last_ts)
            print(f"  150,000 requested -> Returned: {count:,} bars | Oldest: {format_ts(first_ts)} | Newest: {format_ts(last_ts)}")
        else:
            print(f"  150,000 requested -> None returned. Error: {err_150k}")

        # Test 2: copy_rates_from with 300,000 bars
        rates_300k = mt5.copy_rates_from(sym, mt5.TIMEFRAME_M1, now, 300000)
        err_300k = mt5.last_error()
        if rates_300k is not None and len(rates_300k) > 0:
            count = len(rates_300k)
            first_ts = rates_300k[0]['time']
            last_ts = rates_300k[-1]['time']
            results[sym]["300k_count"] = count
            results[sym]["300k_first"] = format_ts(first_ts)
            results[sym]["300k_last"] = format_ts(last_ts)
            print(f"  300,000 requested -> Returned: {count:,} bars | Oldest: {format_ts(first_ts)} | Newest: {format_ts(last_ts)}")
        else:
            print(f"  300,000 requested -> None returned. Error: {err_300k}")

        # Test 3: probe date range prior to August 11, 2026 (the previous wall)
        # Check January 2026 to June 2026
        dt_start = datetime.datetime(2026, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
        dt_end = datetime.datetime(2026, 6, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
        rates_range = mt5.copy_rates_range(sym, mt5.TIMEFRAME_M1, dt_start, dt_end)
        err_range = mt5.last_error()
        if rates_range is not None and len(rates_range) > 0:
            count = len(rates_range)
            first_ts = rates_range[0]['time']
            last_ts = rates_range[-1]['time']
            results[sym]["range_2026_h1_count"] = count
            results[sym]["range_2026_h1_first"] = format_ts(first_ts)
            results[sym]["range_2026_h1_last"] = format_ts(last_ts)
            print(f"  2026 H1 range query -> Returned: {count:,} bars | Oldest: {format_ts(first_ts)} | Newest: {format_ts(last_ts)}")
        else:
            print(f"  2026 H1 range query -> 0 bars. Error: {err_range}")

        # Test 4: probe 2025 date range (Dukascopy overlap check)
        dt_2025_start = datetime.datetime(2025, 6, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
        dt_2025_end = datetime.datetime(2025, 7, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
        rates_2025 = mt5.copy_rates_range(sym, mt5.TIMEFRAME_M1, dt_2025_start, dt_2025_end)
        err_2025 = mt5.last_error()
        if rates_2025 is not None and len(rates_2025) > 0:
            count = len(rates_2025)
            first_ts = rates_2025[0]['time']
            last_ts = rates_2025[-1]['time']
            results[sym]["range_2025_count"] = count
            results[sym]["range_2025_first"] = format_ts(first_ts)
            results[sym]["range_2025_last"] = format_ts(last_ts)
            print(f"  2025 June range query -> Returned: {count:,} bars | Oldest: {format_ts(first_ts)} | Newest: {format_ts(last_ts)}")
        else:
            print(f"  2025 June range query -> 0 bars. Error: {err_2025}")

    mt5.shutdown()

    # Save probe results JSON
    os.makedirs("scratch", exist_ok=True)
    with open("scratch/probe_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved probe results to scratch/probe_results.json")

if __name__ == "__main__":
    main()
