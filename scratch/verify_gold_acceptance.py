"""
FLUX V2.1 — Step 1: Final Read-Only XAUUSD Baseline Acceptance Verification
"""
import os
import sys
import json
import hashlib
from datetime import datetime, timezone
import pyarrow.parquet as pq

def calculate_sha256(filepath: str) -> str:
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            sha.update(chunk)
    return sha.hexdigest().upper()

def verify_gold_acceptance():
    print("=" * 70)
    print("STEP 1: FINAL READ-ONLY XAUUSD BASELINE ACCEPTANCE VERIFICATION")
    print("=" * 70)

    # 1. Verify V1 Champion Model
    v1_path = "models/flux_rf_barrier_v1.0.joblib"
    expected_v1_sha = "FAA0E976A47567478EFA6CAC6229D44DAF63BFF4334A2F5535C015AFA7A7C54A"
    actual_v1_sha = calculate_sha256(v1_path)
    assert actual_v1_sha == expected_v1_sha, f"V1 Champion SHA mismatch: {actual_v1_sha}"
    print(f"[OK] V1 Champion Model SHA256 verified: {actual_v1_sha}")

    # 2. Verify Original Expanded Manifest
    orig_manifest_path = "data/v2/v2.1_expanded/manifest_xauusd_expanded.json"
    with open(orig_manifest_path, "r") as f:
        orig_manifest = json.load(f)
    print(f"\nVerifying {len(orig_manifest['files'])} files in original manifest ({orig_manifest_path})...")
    for fpath, meta in orig_manifest["files"].items():
        assert os.path.exists(fpath), f"File missing: {fpath}"
        actual_sha = calculate_sha256(fpath)
        assert actual_sha == meta["sha256"], f"SHA mismatch for {fpath}: expected {meta['sha256']}, got {actual_sha}"
        if fpath.endswith(".parquet"):
            num_rows = pq.read_metadata(fpath).num_rows
            assert num_rows == meta["rows"], f"Row mismatch for {fpath}: expected {meta['rows']}, got {num_rows}"
    print("[OK] All original gold expansion files verified against manifest 100%.")

    # 3. Verify Extension Manifest
    ext_manifest_path = "data/v2/v2.1_expanded/extensions/XAUUSD/manifest_gold_depth_extension.json"
    with open(ext_manifest_path, "r") as f:
        ext_manifest = json.load(f)
    print(f"\nVerifying {len(ext_manifest['files'])} files in extension manifest ({ext_manifest_path})...")
    for fpath, meta in ext_manifest["files"].items():
        assert os.path.exists(fpath), f"File missing: {fpath}"
        actual_sha = calculate_sha256(fpath)
        assert actual_sha == meta["sha256"], f"SHA mismatch for {fpath}: expected {meta['sha256']}, got {actual_sha}"
        if fpath.endswith(".parquet"):
            num_rows = pq.read_metadata(fpath).num_rows
            assert num_rows == meta["rows"], f"Row mismatch for {fpath}: expected {meta['rows']}, got {num_rows}"
    print("[OK] All extension files verified against manifest 100%.")

    # 4. Verify Complete Native Datasets
    complete_native = {
        "M1": ("data/v2/v2.1_expanded/extensions/XAUUSD/processed/complete_native/xauusd_m1_complete.parquet", 5530422, "2011-01-02T22:01:00+00:00", "2026-11-20T21:44:00+00:00"),
        "M5": ("data/v2/v2.1_expanded/extensions/XAUUSD/processed/complete_native/xauusd_m5_complete.parquet", 1109565, "2011-01-02T22:00:00+00:00", "2026-11-20T21:40:00+00:00"),
        "M15": ("data/v2/v2.1_expanded/processed/XAUUSD/native/xauusd_m15.parquet", 370593, "2011-01-02T22:00:00+00:00", "2026-11-20T21:30:00+00:00"),
        "M30": ("data/v2/v2.1_expanded/processed/XAUUSD/native/xauusd_m30.parquet", 185762, "2011-01-02T22:00:00+00:00", "2026-11-20T21:30:00+00:00"),
        "H1": ("data/v2/v2.1_expanded/processed/XAUUSD/native/xauusd_h1.parquet", 93144, "2011-01-02T22:00:00+00:00", "2026-11-20T21:00:00+00:00"),
        "H4": ("data/v2/v2.1_expanded/processed/XAUUSD/native/xauusd_h4.parquet", 25167, "2011-01-02T20:00:00+00:00", "2026-11-20T20:00:00+00:00"),
        "D1": ("data/v2/v2.1_expanded/processed/XAUUSD/native/xauusd_d1.parquet", 4904, "2011-01-02T00:00:00+00:00", "2026-11-20T00:00:00+00:00"),
    }

    print("\nVerifying Complete Native Datasets (7 timeframes)...")
    for tf, (path, exp_rows, exp_first, exp_last) in complete_native.items():
        tbl = pq.read_table(path, columns=["timestamp_utc"])
        rows = tbl.num_rows
        first_ts = tbl["timestamp_utc"][0].as_py()
        last_ts = tbl["timestamp_utc"][-1].as_py()
        assert rows == exp_rows, f"Native {tf} row mismatch: expected {exp_rows}, got {rows}"
        assert first_ts == exp_first, f"Native {tf} first_utc mismatch: expected {exp_first}, got {first_ts}"
        assert last_ts == exp_last, f"Native {tf} last_utc mismatch: expected {exp_last}, got {last_ts}"
        print(f"[OK] Native {tf:4s}: {rows:,} rows | First: {first_ts} | Last: {last_ts}")

    # 5. Verify Complete Derived Datasets
    complete_derived = {
        "M5": ("data/v2/v2.1_expanded/extensions/XAUUSD/processed/complete_derived_from_M1/xauusd_m5_complete_derived.parquet", 1109565, "2011-01-02T22:00:00+00:00", "2026-11-20T21:40:00+00:00"),
        "M15": ("data/v2/v2.1_expanded/extensions/XAUUSD/processed/complete_derived_from_M1/xauusd_m15_complete_derived.parquet", 370593, "2011-01-02T22:00:00+00:00", "2026-11-20T21:30:00+00:00"),
        "M30": ("data/v2/v2.1_expanded/extensions/XAUUSD/processed/complete_derived_from_M1/xauusd_m30_complete_derived.parquet", 185762, "2011-01-02T22:00:00+00:00", "2026-11-20T21:30:00+00:00"),
        "H1": ("data/v2/v2.1_expanded/extensions/XAUUSD/processed/complete_derived_from_M1/xauusd_h1_complete_derived.parquet", 93144, "2011-01-02T22:00:00+00:00", "2026-11-20T21:00:00+00:00"),
        "H4": ("data/v2/v2.1_expanded/extensions/XAUUSD/processed/complete_derived_from_M1/xauusd_h4_complete_derived.parquet", 25167, "2011-01-02T20:00:00+00:00", "2026-11-20T20:00:00+00:00"),
        "D1": ("data/v2/v2.1_expanded/extensions/XAUUSD/processed/complete_derived_from_M1/xauusd_d1_complete_derived.parquet", 4904, "2011-01-02T00:00:00+00:00", "2026-11-20T00:00:00+00:00"),
    }

    print("\nVerifying Complete Derived Datasets (6 timeframes)...")
    for tf, (path, exp_rows, exp_first, exp_last) in complete_derived.items():
        tbl = pq.read_table(path, columns=["timestamp_utc"])
        rows = tbl.num_rows
        first_ts = tbl["timestamp_utc"][0].as_py()
        last_ts = tbl["timestamp_utc"][-1].as_py()
        assert rows == exp_rows, f"Derived {tf} row mismatch: expected {exp_rows}, got {rows}"
        assert first_ts == exp_first, f"Derived {tf} first_utc mismatch: expected {exp_first}, got {first_ts}"
        assert last_ts == exp_last, f"Derived {tf} last_utc mismatch: expected {exp_last}, got {last_ts}"
        print(f"[OK] Derived {tf:4s}: {rows:,} rows | First: {first_ts} | Last: {last_ts}")

    # 6. Verify 100.0000% Cross-Track Parity
    comp_rep_path = "data/v2/v2.1_expanded/extensions/XAUUSD/processed/comparison/xauusd_full_depth_comparison_report.json"
    with open(comp_rep_path, "r") as f:
        comp_rep = json.load(f)
    print("\nVerifying 100.0000% Parity in Comparison Audit Report...")
    for tf, cdata in comp_rep.items():
        assert cdata["exact_match_percentage"] == 100.0, f"Discrepancy in {tf}: {cdata['exact_match_percentage']}%"
        assert cdata["discrepant_bars"] == 0, f"Discrepant bars in {tf}: {cdata['discrepant_bars']}"
        assert cdata["native_only_bars"] == 0, f"Native only bars in {tf}: {cdata['native_only_bars']}"
        assert cdata["derived_only_bars"] == 0, f"Derived only bars in {tf}: {cdata['derived_only_bars']}"
        print(f"[OK] {tf:4s}: {cdata['common_overlap_bars']:,} overlap bars | 100.0000% matches | 0 discrepancies")

    print("\n" + "=" * 70)
    print("STEP 1 READ-ONLY XAUUSD ACCEPTANCE: 100% PASSED")
    print("=" * 70)

if __name__ == "__main__":
    verify_gold_acceptance()
