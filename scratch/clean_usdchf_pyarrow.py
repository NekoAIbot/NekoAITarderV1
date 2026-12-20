import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
import os
import shutil

p = "data/v2/v2.1_expanded/processed/USDCHF/native/usdchf_m1.parquet"
raw_p = "data/v2/v2.1_expanded/raw/USDCHF/M1/usdchf_m1_native_raw.parquet"

print("Reading USDCHF M1 table into PyArrow columnar format...")
tbl = pq.read_table(p)
print(f"Table read: {tbl.num_rows:,} rows, {tbl.nbytes / (1024*1024):.1f} MB in PyArrow columnar RAM.")

# Sort table directly in PyArrow compute
print("Sorting by timestamp_utc in PyArrow C++ engine...")
indices = pc.sort_indices(tbl["timestamp_utc"], sort_keys=[("timestamp_utc", "ascending")])
sorted_tbl = tbl.take(indices)

# Now iterate in batches to drop exact duplicate timestamps
print("Deduplicating sorted table...")
tmp_p = p + ".clean.tmp"
schema = tbl.schema

with pq.ParquetWriter(tmp_p, schema, compression="snappy") as writer:
    last_ts = None
    dupes = 0
    clean_cnt = 0
    # Process in batches of 200k rows
    n_total = sorted_tbl.num_rows
    batch_size = 200000
    for offset in range(0, n_total, batch_size):
        sub_tbl = sorted_tbl.slice(offset, batch_size)
        ts_arr = sub_tbl["timestamp_utc"]
        
        # Build mask for non-duplicates
        mask = []
        for t in ts_arr.to_pylist():
            if t == last_ts:
                mask.append(False)
                dupes += 1
            else:
                mask.append(True)
                last_ts = t
                clean_cnt += 1
        
        filtered = sub_tbl.filter(pa.array(mask))
        if filtered.num_rows > 0:
            writer.write_table(filtered)

print(f"Deduplication complete. Dropped {dupes} duplicate rows. Final clean rows: {clean_cnt:,}")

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

print(f"Verified USDCHF M1: Non-monotonic={non_monotonic} | QC: {'PASSED' if non_monotonic == 0 else 'FAILED'}")
