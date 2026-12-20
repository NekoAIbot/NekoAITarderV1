import sys
import MetaTrader5 as mt5

print("Starting python script...", flush=True)
res = mt5.initialize()
print(f"mt5.initialize() = {res}", flush=True)
if res:
    print(f"version: {mt5.version()}", flush=True)
    mt5.shutdown()
    print("mt5.shutdown() called", flush=True)
