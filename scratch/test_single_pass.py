import os
import pyarrow.parquet as pq
from datetime import datetime, timezone

m1_path = "data/v2/v2.1_expanded/processed/EURUSD/native/eurusd_m1.parquet"
pfile = pq.ParquetFile(m1_path)

# Test single pass on first 10,000 rows
print("Testing single-pass multi-timeframe aggregation logic...")

target_tfs = [
    ("M5", 300),
    ("M15", 900),
    ("M30", 1800),
    ("H1", 3600),
    ("H4", 14400),
    ("D1", 86400),
]

state = {}
for name, dur_sec in target_tfs:
    state[name] = {
        "dur_sec": dur_sec,
        "cur_bucket": None,
        "o": 0.0, "h": -1e9, "l": 1e9, "c": 0.0, "v": 0.0, "s_sum": 0.0, "cnt": 0,
        "out_ts": [], "out_o": [], "out_h": [], "out_l": [], "out_c": [], "out_v": [], "out_s": []
    }

b = next(pfile.iter_batches(batch_size=10000, columns=["timestamp_utc", "open", "high", "low", "close", "volume", "spread"]))
ts_list = b["timestamp_utc"].to_pylist()
o_list = b["open"].to_pylist()
h_list = b["high"].to_pylist()
l_list = b["low"].to_pylist()
c_list = b["close"].to_pylist()
v_list = b["volume"].to_pylist()
s_list = b["spread"].to_pylist()

for i in range(len(ts_list)):
    dt = datetime.fromisoformat(ts_list[i])
    ts = int(dt.timestamp())
    o, h, l, c, v, s = o_list[i], h_list[i], l_list[i], c_list[i], v_list[i], s_list[i]
    
    for name, st in state.items():
        dur_sec = st["dur_sec"]
        bucket = (ts // dur_sec) * dur_sec
        if bucket != st["cur_bucket"]:
            if st["cur_bucket"] is not None:
                st["out_ts"].append(datetime.fromtimestamp(st["cur_bucket"], tz=timezone.utc).isoformat())
                st["out_o"].append(st["o"])
                st["out_h"].append(st["h"])
                st["out_l"].append(st["l"])
                st["out_c"].append(st["c"])
                st["out_v"].append(st["v"])
                st["out_s"].append(st["s_sum"] / st["cnt"])
            st["cur_bucket"] = bucket
            st["o"] = o
            st["h"] = h
            st["l"] = l
            st["c"] = c
            st["v"] = v
            st["s_sum"] = s
            st["cnt"] = 1
        else:
            if h > st["h"]: st["h"] = h
            if l < st["l"]: st["l"] = l
            st["c"] = c
            st["v"] += v
            st["s_sum"] += s
            st["cnt"] += 1

for name, st in state.items():
    print(f"  {name:4s}: aggregated {len(st['out_ts'])} bars from 10k M1 bars")

print("Single-pass test successful!")
