import json
import hashlib
import os

def get_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()

p = "data/v2/v2.1_expanded/extensions/XAUUSD/manifest_gold_depth_extension.json"
with open(p, "r") as f:
    d = json.load(f)

print(f"VERIFYING GOLD EXTENSION MANIFEST ({len(d['files'])} files):")
mismatches = 0
for fp, meta in d["files"].items():
    if not os.path.exists(fp):
        print(f"  MISSING: {fp}")
        mismatches += 1
        continue
    exp_sha = meta["sha256"]
    calc_sha = get_sha256(fp)
    if calc_sha != exp_sha:
        print(f"  MISMATCH: {fp} (calc {calc_sha} != exp {exp_sha})")
        mismatches += 1
    else:
        rows_str = f"{meta['rows']:,}" if meta.get('rows') is not None else "N/A (JSON)"
        print(f"  OK: {os.path.basename(fp):50s} | SHA256={calc_sha[:16]}... | rows={rows_str}")

print(f"\nGold Extension Manifest Integrity: {len(d['files']) - mismatches} / {len(d['files'])} VALIDATED! (Mismatches: {mismatches})")
