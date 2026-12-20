import os
import json
import hashlib

def get_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()

print("=" * 80)
print("INDEPENDENT MANIFEST & BASELINE INTEGRITY VERIFICATION")
print("=" * 80)

# 1. Gold extension manifest
gold_manifest_p = "data/v2/v2.1_expanded/extensions/XAUUSD/manifest_gold_depth_extension.json"
if os.path.exists(gold_manifest_p):
    with open(gold_manifest_p, "r") as f:
        g_mf = json.load(f)
    print(f"\n1. Gold Extension Manifest: {gold_manifest_p}")
    print(f"   Generated: {g_mf.get('generated_at')}")
    mismatches = 0
    for fp, meta in g_mf.get("files", {}).items():
        sha = meta if isinstance(meta, str) else meta.get("sha256")
        if not os.path.exists(fp):
            print(f"   MISSING: {fp}")
            mismatches += 1
        elif get_sha256(fp) != sha:
            print(f"   MISMATCH: {fp}")
            mismatches += 1
    print(f"   Validation: {len(g_mf.get('files', {})) - mismatches} / {len(g_mf.get('files', {}))} files verified. (Mismatches: {mismatches})")
else:
    print(f"Gold extension manifest NOT found at {gold_manifest_p}")

# 2. V2 baseline manifests
print("\n2. Scanning data/v2/manifests:")
if os.path.exists("data/v2/manifests"):
    for mf in os.listdir("data/v2/manifests"):
        mf_p = os.path.join("data/v2/manifests", mf)
        print(f"   Manifest: {mf_p} ({os.path.getsize(mf_p):,} bytes)")
        try:
            with open(mf_p, "r") as f:
                data = json.load(f)
            files = data.get("files", {})
            mismatches = 0
            for fp, meta in files.items():
                expected_sha = meta if isinstance(meta, str) else meta.get("sha256")
                if os.path.exists(fp):
                    if get_sha256(fp) != expected_sha:
                        mismatches += 1
                else:
                    mismatches += 1
            print(f"     Validation: {len(files) - mismatches} / {len(files)} files matched (Mismatches: {mismatches})")
        except Exception as e:
            print(f"     Error reading {mf_p}: {e}")

# 3. V1 champion model files
print("\n3. Scanning models/v1:")
if os.path.exists("models/v1"):
    for root, dirs, files in os.walk("models/v1"):
        for f in files:
            fp = os.path.join(root, f)
            print(f"   {fp} | size={os.path.getsize(fp):,} | SHA256={get_sha256(fp)}")
else:
    print("models/v1 does not exist.")

# 4. Check raw data baselines (Dukascopy / raw baseline)
print("\n4. Scanning data/v2/raw and data/baseline:")
for base_dir in ["data/v2/raw", "data/raw", "data/baseline"]:
    if os.path.exists(base_dir):
        for root, dirs, files in os.walk(base_dir):
            for f in files:
                fp = os.path.join(root, f)
                if fp.endswith(".parquet") or fp.endswith(".csv"):
                    print(f"   {fp} | size={os.path.getsize(fp):,} | SHA256={get_sha256(fp)}")
