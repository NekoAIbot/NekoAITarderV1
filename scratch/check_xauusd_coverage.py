import os
import json
import pyarrow.parquet as pq

# Check XAUUSD files
xau_files = {
    "M1": "data/v2/v2.1_expanded/extensions/XAUUSD/processed/complete_native/xauusd_m1_complete.parquet",
    "M5": "data/v2/v2.1_expanded/extensions/XAUUSD/processed/complete_native/xauusd_m5_complete.parquet",
    "M15": "data/v2/v2.1_expanded/processed/XAUUSD/native/xauusd_m15.parquet",
    "M30": "data/v2/v2.1_expanded/processed/XAUUSD/native/xauusd_m30.parquet",
    "H1": "data/v2/v2.1_expanded/processed/XAUUSD/native/xauusd_h1.parquet",
    "H4": "data/v2/v2.1_expanded/processed/XAUUSD/native/xauusd_h4.parquet",
    "D1": "data/v2/v2.1_expanded/processed/XAUUSD/native/xauusd_d1.parquet",
}

xau_der_files = {
    "M5": "data/v2/v2.1_expanded/extensions/XAUUSD/processed/complete_derived_from_M1/xauusd_m5_complete_derived.parquet",
    "M15": "data/v2/v2.1_expanded/extensions/XAUUSD/processed/complete_derived_from_M1/xauusd_m15_complete_derived.parquet",
    "M30": "data/v2/v2.1_expanded/extensions/XAUUSD/processed/complete_derived_from_M1/xauusd_m30_complete_derived.parquet",
    "H1": "data/v2/v2.1_expanded/extensions/XAUUSD/processed/complete_derived_from_M1/xauusd_h1_complete_derived.parquet",
    "H4": "data/v2/v2.1_expanded/extensions/XAUUSD/processed/complete_derived_from_M1/xauusd_h4_complete_derived.parquet",
    "D1": "data/v2/v2.1_expanded/extensions/XAUUSD/processed/complete_derived_from_M1/xauusd_d1_complete_derived.parquet",
}

print("XAUUSD Coverage:")
for tf, fp in xau_files.items():
    meta = pq.read_metadata(fp)
    pf = pq.ParquetFile(fp)
    b0 = next(pf.iter_batches(batch_size=1, columns=["timestamp_utc"]))
    # Read last batch
    for b in pf.iter_batches(batch_size=50000, columns=["timestamp_utc"]):
        b_last = b
    print(f"  {tf:4s} Native : rows={meta.num_rows:9,d} | first={b0['timestamp_utc'][0]} | last={b_last['timestamp_utc'][-1]}")

for tf, fp in xau_der_files.items():
    meta = pq.read_metadata(fp)
    pf = pq.ParquetFile(fp)
    b0 = next(pf.iter_batches(batch_size=1, columns=["timestamp_utc"]))
    for b in pf.iter_batches(batch_size=50000, columns=["timestamp_utc"]):
        b_last = b
    print(f"  {tf:4s} Derived: rows={meta.num_rows:9,d} | first={b0['timestamp_utc'][0]} | last={b_last['timestamp_utc'][-1]}")
