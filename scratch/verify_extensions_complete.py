import os
import json
import hashlib
import pyarrow.parquet as pq

manifest_path = "data/v2/v2.1_expanded/extensions/manifest_all_fx_extensions.json"

def get_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()

with open(manifest_path, "r") as f:
    mf = json.load(f)

print("=" * 80)
print("EXTENSIONS MASTER MANIFEST INTEGRITY VERIFICATION")
print("=" * 80)
print(f"Generated at: {mf['generated_at']}")
print(f"Terminal Account: {mf['terminal_account']}")
print(f"Recorded Files: {len(mf['files'])}")

mismatches = 0
total_bytes = 0

for fpath, meta in mf["files"].items():
    if not os.path.exists(fpath):
        print(f"MISSING: {fpath}")
        mismatches += 1
        continue
    actual_size = os.path.getsize(fpath)
    total_bytes += actual_size
    if actual_size != meta["size_bytes"]:
        print(f"SIZE MISMATCH: {fpath} (actual {actual_size} != manifest {meta['size_bytes']})")
        mismatches += 1
        continue
    calc_sha = get_sha256(fpath)
    if calc_sha != meta["sha256"]:
        print(f"SHA256 MISMATCH: {fpath}")
        mismatches += 1

print(f"\nManifest Verification Result: {len(mf['files']) - mismatches} / {len(mf['files'])} files VALIDATED (Mismatches: {mismatches})")
print(f"Total Size of Extension Datasets: {total_bytes / (1024*1024):.2f} MB ({total_bytes / (1024**3):.2f} GB)")

print("\n" + "=" * 80)
print("DETAILED EXTENDED COVERAGE PER FX INSTRUMENT")
print("=" * 80)

for sym in mf["symbols"]:
    s_data = mf["summary"][sym]
    print(f"\n--- {sym} ---")
    print("Complete Native History:")
    for tf, n_info in s_data["native"].items():
        first_ts = n_info.get("first_utc") or n_info.get("complete_first_utc")
        last_ts = n_info.get("last_utc") or n_info.get("complete_last_utc")
        rows = n_info.get("complete_rows") or n_info.get("rows")
        ext = n_info.get("extension_rows", 0)
        qc = n_info.get("qc_status", "PASSED")
        print(f"  {tf:4s}: rows={rows:10,d} | ext_rows={ext:9,d} | first={first_ts} | last={last_ts} | qc={qc}")
    print("Complete M1-Derived History:")
    for tf, d_info in s_data["derived"].items():
        print(f"  {tf:4s}: rows={d_info['rows']:10,d} | first={d_info['first_utc']} | last={d_info['last_utc']}")
    print("Full Depth Parity Audit:")
    for tf, c_info in s_data["comparison"].items():
        print(f"  {tf:4s}: overlap={c_info['common_overlap_bars']:10,d} | matches={c_info['exact_matching_bars']:10,d} ({c_info['exact_match_percentage']:.4f}%) | discrepant={c_info['discrepant_bars']:5,d} | nat_only={c_info['native_only_bars']:9,d} | der_only={c_info['derived_only_bars']:9,d}")
