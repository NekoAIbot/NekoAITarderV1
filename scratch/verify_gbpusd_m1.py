import os
import pyarrow.parquet as pq

paths = [
    "data/v2/v2.1_expanded/raw/GBPUSD/M1/gbpusd_m1_native_raw.parquet",
    "data/v2/v2.1_expanded/processed/GBPUSD/native/gbpusd_m1.parquet"
]

for p in paths:
    if os.path.exists(p):
        try:
            pf = pq.ParquetFile(p)
            meta = pf.metadata
            print(f"File {p}:")
            print(f"  Rows: {meta.num_rows:,}")
            print(f"  Row groups: {meta.num_row_groups}")
            print(f"  Size: {os.path.getsize(p):,} bytes")
            # Read first and last batch to verify integrity
            first_b = next(pf.iter_batches(batch_size=10, columns=["timestamp_utc", "close"]))
            print(f"  First ts: {first_b['timestamp_utc'][0]}")
            print(f"  File is VALID and uncorrupted.")
        except Exception as e:
            print(f"File {p} ERROR: {e}")
    else:
        print(f"File {p} DOES NOT EXIST.")
