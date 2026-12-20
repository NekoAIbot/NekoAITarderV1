import MetaTrader5 as mt5

def check_fx_info():
    mt5.initialize()
    fx_symbols = ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"]
    for s in fx_symbols:
        mt5.symbol_select(s, True)
        info = mt5.symbol_info(s)
        rates = mt5.copy_rates_from_pos(s, mt5.TIMEFRAME_M1, 0, 5)
        spread_val = rates[0]['spread'] if rates is not None and len(rates) > 0 else None
        print(f"{s:6s} | digits: {info.digits} | point: {info.point} | trade_tick_size: {info.trade_tick_size} | sample spread int: {spread_val}")
    mt5.shutdown()

if __name__ == "__main__":
    check_fx_info()
