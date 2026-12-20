import pyarrow.parquet as pq

p = "data/v2/v2.1_expanded/extensions/USDCHF/processed/complete_native/usdchf_m1_complete.parquet"
pf = pq.ParquetFile(p)

prev_ts = None
non_monotonic = 0
for b in pf.iter_batches(batch_size=100000, columns=["timestamp_utc"]):
    ts = b["timestamp_utc"].to_pylist()
    if prev_ts is not None and prev_ts >= ts[0]:
        non_monotonic += 1
        print(f"Batch boundary seam: prev={prev_ts}, curr={ts[0]}")
    for j in range(len(ts) - 1):
        if ts[j] >= ts[j+1]:
            non_monotonic += 1
            if non_monotonic < 5:
                print(f"Internal seam: {ts[j]} >= {ts[j+1]}")
    prev_ts = ts[-1]

print(f"Total non-monotonic in USDCHF complete native M1: {non_monotonic}")
