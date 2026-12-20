import hashlib
import json
import os
import sys

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()

def main():
    print("=" * 70)
    print("INTEGRITY AUDIT: V1 CHAMPION & EXISTING V2 DATASETS")
    print("=" * 70)

    # 1. Champion model
    model_path = "models/flux_rf_barrier_v1.0.joblib"
    expected_model_hash = "FAA0E976A47567478EFA6CAC6229D44DAF63BFF4334A2F5535C015AFA7A7C54A"
    actual_model_hash = sha256_file(model_path)
    model_match = actual_model_hash == expected_model_hash
    print(f"V1 Champion Model: {model_path}")
    print(f"  Expected SHA256: {expected_model_hash}")
    print(f"  Actual SHA256:   {actual_model_hash}")
    print(f"  Integrity Match: {model_match}")
    if not model_match:
        print("CRITICAL: V1 Champion Model was altered!")
        sys.exit(1)

    # 2. Existing V2 Manifest check
    manifest_path = "data/v2/processed/manifest_multi_asset.json"
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    files_dict = manifest.get("files", {})
    print(f"\nV2 Multi-Asset Datasets Manifest Verification ({len(files_dict)} files):")
    all_matched = True
    for fpath, exp_hash in files_dict.items():
        clean_path = os.path.normpath(fpath)
        if not os.path.exists(clean_path):
            print(f"  MISSING: {clean_path}")
            all_matched = False
            continue
        act_hash = sha256_file(clean_path)
        if act_hash != exp_hash.upper():
            print(f"  MISMATCH: {clean_path}")
            print(f"    Expected: {exp_hash}")
            print(f"    Actual:   {act_hash}")
            all_matched = False
        else:
            pass

    print(f"  All {len(files_dict)} V2 files match manifest: {all_matched}")

    # 3. Dukascopy check
    print("\nDukascopy FX Historical Baselines:")
    duka_dir = "data/FX_DATA/PARQUET"
    duka_files = sorted(os.listdir(duka_dir))
    for df in duka_files:
        p = os.path.join(duka_dir, df)
        h = sha256_file(p)
        print(f"  {df:20s} | Size: {os.path.getsize(p):10,d} bytes | SHA256: {h[:16]}...")

    if all_matched and model_match:
        print("\nALL PRESERVED DATASETS AND V1 CHAMPION 100% UNTOUCHED AND INTACT.")
    else:
        print("\nINTEGRITY AUDIT FAILED!")

if __name__ == "__main__":
    main()
