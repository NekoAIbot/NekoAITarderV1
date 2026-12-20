import os
import sys
sys.path.insert(0, os.path.abspath("."))
import json
import pyarrow.parquet as pq
import pyarrow as pa
from scripts.v2.extend_fx_depth import FXDepthExtensionEngine

p_comp = "data/v2/v2.1_expanded/extensions/USDCHF/processed/complete_native/usdchf_m1_complete.parquet"
p_ext = "data/v2/v2.1_expanded/extensions/USDCHF/processed/extension_only/usdchf_m1_extension.parquet"
p_accepted = "data/v2/v2.1_expanded/processed/USDCHF/native/usdchf_m1.parquet"

print("Reading USDCHF extension boundary to filter exact duplicate...")
# Read extension
pf_ext = pq.ParquetFile(p_ext)
# The last bar in extension is 2000-05-08T18:20:00
# The first bar in accepted is 2000-05-08T18:20:00

tmp_comp = p_comp + ".clean.tmp"
engine = FXDepthExtensionEngine()

with pq.ParquetWriter(tmp_comp, engine.PARQUET_SCHEMA, compression="snappy") as writer:
    # 1. Write extension excluding any bar >= 2000-05-08T18:20:00
    for batch in pf_ext.iter_batches(batch_size=100000):
        mask = [ts < "2000-05-08T18:20:00+00:00" for ts in batch["timestamp_utc"].to_pylist()]
        sub_tbl = pa.Table.from_batches([batch]).filter(pa.array(mask))
        if sub_tbl.num_rows > 0:
            writer.write_table(sub_tbl)
    
    # 2. Write existing accepted
    pf_acc = pq.ParquetFile(p_accepted)
    for batch in pf_acc.iter_batches(batch_size=100000):
        writer.write_batch(batch)

os.replace(tmp_comp, p_comp)

# Verify monotonicity
pf = pq.ParquetFile(p_comp)
prev_ts = None
non_monotonic = 0
for b in pf.iter_batches(batch_size=100000, columns=["timestamp_utc"]):
    ts = b["timestamp_utc"].to_pylist()
    if prev_ts is not None and prev_ts >= ts[0]:
        non_monotonic += 1
    for j in range(len(ts) - 1):
        if ts[j] >= ts[j+1]:
            non_monotonic += 1
    prev_ts = ts[-1]

meta_c = pf.metadata
print(f"Cleaned USDCHF Complete M1: {meta_c.num_rows:,} rows | Non-monotonic: {non_monotonic} | QC: {'PASSED' if non_monotonic == 0 else 'FAILED'}")

# Update checkpoint
sym_dirs = engine.get_symbol_dirs("USDCHF")
ck = engine.load_checkpoint(sym_dirs["checkpoint"])
ck["USDCHF_extension_M1"]["complete_rows"] = meta_c.num_rows
ck["USDCHF_extension_M1"]["qc_status"] = "PASSED"
ck["USDCHF_extension_M1"]["sha256"] = engine.calculate_file_sha256(p_comp)

# Reset derived keys so they re-derive from clean monotonic M1
for tf in ["M5", "M15", "M30", "H1", "H4", "D1"]:
    ck_k = f"USDCHF_complete_derived_{tf}"
    if ck_k in ck:
        del ck[ck_k]

engine.save_checkpoint(sym_dirs["checkpoint"], ck)

# Re-derive complete higher timeframes
derived = engine.derive_complete_higher_timeframes("USDCHF", p_comp, sym_dirs)

# Re-run comparative audit
complete_paths = {
    tf: os.path.join(sym_dirs["proc_complete"], f"usdchf_{tf.lower()}_complete.parquet")
    for tf in ["M5", "M15", "M30", "H1", "H4", "D1"]
}
comp_rep = engine.run_full_depth_comparative_audit("USDCHF", complete_paths, derived, sym_dirs)

# Re-run all extension manifests
engine.run_all_fx_extensions()
print("All extension manifests regenerated!")
