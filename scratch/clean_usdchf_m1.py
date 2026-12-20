import pyarrow.parquet as pq
import pyarrow as pa
import os
import shutil

p = "data/v2/v2.1_expanded/processed/USDCHF/native/usdchf_m1.parquet"
raw_p = "data/v2/v2.1_expanded/raw/USDCHF/M1/usdchf_m1_native_raw.parquet"

tbl = pq.read_table(p)
print(f"Read {tbl.num_rows:,} rows from {p}")

ts = tbl["timestamp_utc"].to_pylist()
o = tbl["open"].to_pylist()
h = tbl["high"].to_pylist()
l = tbl["low"].to_pylist()
c = tbl["close"].to_pylist()
v = tbl["volume"].to_pylist()
s = tbl["spread"].to_pylist()

# Sort by timestamp and drop duplicate timestamps
records = {}
duplicates = 0
for i in range(len(ts)):
    t = ts[i]
    if t in records:
        duplicates += 1
    else:
        records[t] = (o[i], h[i], l[i], c[i], v[i], s[i])

print(f"Found {duplicates:,} duplicate/overlapping timestamps out of {len(ts):,} rows.")

sorted_ts = sorted(records.keys())
clean_o = [records[t][0] for t in sorted_ts]
clean_h = [records[t][1] for t in sorted_ts]
clean_l = [records[t][2] for t in sorted_ts]
clean_c = [records[t][3] for t in sorted_ts]
clean_v = [records[t][4] for t in sorted_ts]
clean_s = [records[t][5] for t in sorted_ts]

schema = tbl.schema
clean_tbl = pa.Table.from_arrays([
    pa.array(sorted_ts),
    pa.array(clean_o, type=pa.float64()),
    pa.array(clean_h, type=pa.float64()),
    pa.array(clean_l, type=pa.float64()),
    pa.array(clean_c, type=pa.float64()),
    pa.array(clean_v, type=pa.float64()),
    pa.array(clean_s, type=pa.float64()),
], schema=schema)

tmp_p = p + ".clean.tmp"
pq.write_table(clean_tbl, tmp_p, compression="snappy")
os.replace(tmp_p, p)
shutil.copyfile(p, raw_p)

# Verify monotonicity
pf = pq.ParquetFile(p)
prev_ts = None
non_monotonic = 0
for b in pf.iter_batches(batch_size=100000, columns=["timestamp_utc"]):
    b_ts = b["timestamp_utc"].to_pylist()
    if prev_ts is not None and prev_ts >= b_ts[0]:
        non_monotonic += 1
    for j in range(len(b_ts)-1):
        if b_ts[j] >= b_ts[j+1]:
            non_monotonic += 1
    prev_ts = b_ts[-1]

print(f"Cleaned USDCHF M1: {clean_tbl.num_rows:,} rows | Non-monotonic: {non_monotonic} | QC: {'PASSED' if non_monotonic == 0 else 'FAILED'}")
