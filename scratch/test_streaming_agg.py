import os
import sys
from datetime import datetime, timezone
import pyarrow as pa
import pyarrow.parquet as pq

# Test iter_batches streaming aggregation on PREV_NATIVE_M1
prev_p = "data/v2/v2.1_expanded/processed/XAUUSD/native/xauusd_m1.parquet"
pfile = pq.ParquetFile(prev_p)

dur_sec = 300  # M5
cur_bucket = None
b_open = 0.0
b_high = -1e9
b_low = 1e9
b_close = 0.0
b_volume = 0.0
b_spread_sum = 0.0
b_count = 0

out_ts = []
out_o = []
out_h = []
out_l = []
out_c = []
out_v = []
out_s = []

print(f"Testing streaming aggregation over {pfile.metadata.num_rows:,} rows...")
for batch in pfile.iter_batches(batch_size=100000, columns=["timestamp_utc", "open", "high", "low", "close", "volume", "spread"]):
    ts_list = batch["timestamp_utc"].to_pylist()
    o_list = batch["open"].to_pylist()
    h_list = batch["high"].to_pylist()
    l_list = batch["low"].to_pylist()
    c_list = batch["close"].to_pylist()
    v_list = batch["volume"].to_pylist()
    s_list = batch["spread"].to_pylist()

    for i in range(len(ts_list)):
        dt = datetime.fromisoformat(ts_list[i])
        ts = int(dt.timestamp())
        bucket = (ts // dur_sec) * dur_sec

        if bucket != cur_bucket:
            if cur_bucket is not None:
                out_ts.append(datetime.fromtimestamp(cur_bucket, tz=timezone.utc).isoformat())
                out_o.append(b_open)
                out_h.append(b_high)
                out_l.append(b_low)
                out_c.append(b_close)
                out_v.append(b_volume)
                out_s.append(b_spread_sum / b_count)
            cur_bucket = bucket
            b_open = o_list[i]
            b_high = h_list[i]
            b_low = l_list[i]
            b_close = c_list[i]
            b_volume = v_list[i]
            b_spread_sum = s_list[i]
            b_count = 1
        else:
            if h_list[i] > b_high:
                b_high = h_list[i]
            if l_list[i] < b_low:
                b_low = l_list[i]
            b_close = c_list[i]
            b_volume += v_list[i]
            b_spread_sum += s_list[i]
            b_count += 1

if cur_bucket is not None:
    out_ts.append(datetime.fromtimestamp(cur_bucket, tz=timezone.utc).isoformat())
    out_o.append(b_open)
    out_h.append(b_high)
    out_l.append(b_low)
    out_c.append(b_close)
    out_v.append(b_volume)
    out_s.append(b_spread_sum / b_count)

print(f"Streaming aggregation produced {len(out_ts):,} M5 bars. Oldest: {out_ts[0]}, Newest: {out_ts[-1]}")
