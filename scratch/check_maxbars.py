import MetaTrader5 as mt5

if not mt5.initialize():
    print("Failed to initialize MT5:", mt5.last_error())
else:
    t_info = mt5.terminal_info()
    a_info = mt5.account_info()
    print("Connected:", t_info.connected)
    print("Trade Allowed:", t_info.trade_allowed)
    print("Build:", t_info.build)
    print("MaxBars:", t_info.maxbars)
    print("Server:", a_info.server if a_info else None)
    print("Login:", a_info.login if a_info else None)
    mt5.shutdown()
