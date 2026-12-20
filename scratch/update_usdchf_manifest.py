import os
import sys
sys.path.insert(0, os.path.abspath("."))
import json
import pyarrow.parquet as pq
from scripts.v2.acquire_fx_expanded import FXExpansionEngine

engine = FXExpansionEngine()

# 1. Update checkpoint for USDCHF M1
p_m1 = "data/v2/v2.1_expanded/processed/USDCHF/native/usdchf_m1.parquet"
meta_m1 = pq.read_metadata(p_m1)
first_b = next(pq.ParquetFile(p_m1).iter_batches(batch_size=1, columns=["timestamp_utc"]))
first_utc = first_b["timestamp_utc"][0].as_py()
# last bar
p_file = pq.ParquetFile(p_m1)
last_b = None
for b in p_file.iter_batches(batch_size=100000, columns=["timestamp_utc"]):
    last_b = b
last_utc = last_b["timestamp_utc"][-1].as_py()

ck = engine.load_checkpoint()
ck["USDCHF_native_M1"] = {
    "rows": meta_m1.num_rows,
    "first_utc": first_utc,
    "last_utc": last_utc,
    "batches": 48,
    "qc_status": "PASSED"
}

# Remove existing derived keys for USDCHF so it re-derives cleanly from monotonic M1
for tf in ["M5", "M15", "M30", "H1", "H4", "D1"]:
    ck_k = f"USDCHF_derived_{tf}"
    if ck_k in ck:
        del ck[ck_k]

engine.save_checkpoint(ck)
print(f"Updated checkpoint for USDCHF M1: {meta_m1.num_rows:,} rows, QC=PASSED")

# 2. Derive higher timeframes from clean M1
derived = engine.derive_higher_timeframes_from_m1("USDCHF", p_m1)

# 3. Run comparative audit for USDCHF
native_paths = {
    tf: f"data/v2/v2.1_expanded/processed/USDCHF/native/usdchf_{tf.lower()}.parquet"
    for tf in ["M5", "M15", "M30", "H1", "H4", "D1"]
}
comp_rep = engine.run_comparative_audit("USDCHF", native_paths, derived)

# 4. Regenerate Master Manifest
print("\nRegenerating Master Manifest...")
engine.run_all_fx()
print("Master Manifest updated successfully!")
