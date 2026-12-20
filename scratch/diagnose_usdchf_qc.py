import pyarrow.parquet as pq

p = "data/v2/v2.1_expanded/processed/USDCHF/native/usdchf_m1.parquet"
pf = pq.ParquetFile(p)

prev_ts = None
non_monotonic = 0
geom_err = 0
total = 0

for b in pf.iter_batches(batch_size=100000, columns=["timestamp_utc", "open", "high", "low", "close"]):
    ts = b["timestamp_utc"].to_pylist()
    o = b["open"].to_pylist()
    h = b["high"].to_pylist()
    l = b["low"].to_pylist()
    c = b["close"].to_pylist()
    n = len(ts)
    total += n
    
    if prev_ts is not None and prev_ts >= ts[0]:
        non_monotonic += 1
        if non_monotonic < 5:
            print(f"Batch boundary non-monotonic: prev={prev_ts}, curr={ts[0]}")
            
    for j in range(n - 1):
        if ts[j] >= ts[j+1]:
            non_monotonic += 1
            if non_monotonic < 5:
                print(f"Internal non-monotonic: {ts[j]} >= {ts[j+1]}")
                
    for j in range(n):
        if h[j] < l[j] or h[j] < o[j] or h[j] < c[j] or l[j] > o[j] or l[j] > c[j]:
            geom_err += 1
            if geom_err < 5:
                print(f"Geom error at {ts[j]}: O={o[j]}, H={h[j]}, L={l[j]}, C={c[j]}")
                
    prev_ts = ts[-1]

print(f"USDCHF M1 Total Rows: {total:,} | Non-monotonic: {non_monotonic} | Geometry Errors: {geom_err}")
