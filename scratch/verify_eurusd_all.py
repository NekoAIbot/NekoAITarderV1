import os
import pyarrow.parquet as pq

eurusd_files = [
    "data/v2/v2.1_expanded/processed/EURUSD/native/eurusd_m1.parquet",
    "data/v2/v2.1_expanded/processed/EURUSD/native/eurusd_m5.parquet",
    "data/v2/v2.1_expanded/processed/EURUSD/native/eurusd_m15.parquet",
    "data/v2/v2.1_expanded/processed/EURUSD/native/eurusd_m30.parquet",
    "data/v2/v2.1_expanded/processed/EURUSD/native/eurusd_h1.parquet",
    "data/v2/v2.1_expanded/processed/EURUSD/native/eurusd_h4.parquet",
    "data/v2/v2.1_expanded/processed/EURUSD/native/eurusd_d1.parquet",
    "data/v2/v2.1_expanded/processed/EURUSD/derived_from_M1/eurusd_m5_derived.parquet",
    "data/v2/v2.1_expanded/processed/EURUSD/derived_from_M1/eurusd_m15_derived.parquet",
    "data/v2/v2.1_expanded/processed/EURUSD/derived_from_M1/eurusd_m30_derived.parquet",
    "data/v2/v2.1_expanded/processed/EURUSD/derived_from_M1/eurusd_h1_derived.parquet",
    "data/v2/v2.1_expanded/processed/EURUSD/derived_from_M1/eurusd_h4_derived.parquet",
    "data/v2/v2.1_expanded/processed/EURUSD/derived_from_M1/eurusd_d1_derived.parquet",
]

for p in eurusd_files:
    if os.path.exists(p):
        try:
            pf = pq.ParquetFile(p)
            meta = pf.metadata
            first_b = next(pf.iter_batches(batch_size=1, columns=["timestamp_utc"]))
            print(f"OK: {os.path.basename(p):32s} | rows={meta.num_rows:9,d} | groups={meta.num_row_groups:3d} | first={first_b['timestamp_utc'][0]}")
        except Exception as e:
            print(f"CORRUPT: {p} -> {e}")
    else:
        print(f"MISSING: {p}")
