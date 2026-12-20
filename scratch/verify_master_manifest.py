import json
import os
import hashlib
import pyarrow.parquet as pq

manifest_path = "data/v2/v2.1_expanded/manifest_fx_expanded.json"
with open(manifest_path, "r") as f:
    mf = json.load(f)

print("=" * 80)
print("MASTER MANIFEST INTEGRITY VERIFICATION")
print("=" * 80)
print("Generated at:", mf["generated_at"])
print("Terminal Account:", mf["terminal_account"])
print("Symbols:", mf["symbols"])
print("Total files recorded in manifest:", len(mf["files"]))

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
    h = hashlib.sha256()
    with open(fpath, "rb") as fp:
        while chunk := fp.read(1024 * 1024):
            h.update(chunk)
    calc = h.hexdigest().upper()
    if calc != meta["sha256"]:
        print(f"SHA256 MISMATCH: {fpath}")
        mismatches += 1

print(f"\nManifest Verification Result: {len(mf['files']) - mismatches} / {len(mf['files'])} files VALIDATED (Mismatches: {mismatches})")
print(f"Total Size of Manifested Datasets: {total_bytes / (1024*1024):.2f} MB ({total_bytes / (1024**3):.2f} GB)")

print("\n" + "=" * 80)
print("DETAILED COVERAGE SUMMARY PER FX INSTRUMENT")
print("=" * 80)

for sym in mf["symbols"]:
    s_data = mf["summary"][sym]
    print(f"\n--- {sym} ---")
    print("Native MT5 History:")
    for tf, n_info in s_data["native"].items():
        print(f"  {tf:4s}: rows={n_info['rows']:9,d} | first={n_info['first_utc']} | last={n_info['last_utc']} | qc={n_info['qc_status']}")
    print("M1-Derived History:")
    for tf, d_info in s_data["derived"].items():
        print(f"  {tf:4s}: rows={d_info['rows']:9,d} | first={d_info['first_utc']} | last={d_info['last_utc']}")
    print("Native vs M1-Derived Parity Audit:")
    for tf, c_info in s_data["comparison"].items():
        print(f"  {tf:4s}: overlap={c_info['common_overlap_bars']:9,d} | matches={c_info['exact_matching_bars']:9,d} ({c_info['exact_match_percentage']:.4f}%) | discrepant={c_info['discrepant_bars']:5,d} | nat_only={c_info['native_only_bars']:7,d} | der_only={c_info['derived_only_bars']:7,d}")
