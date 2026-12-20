import os
import json
import hashlib
import pyarrow.parquet as pq
from datetime import datetime, timezone

def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().upper()

ck_path = "data/v2/v2.1_expanded/checkpoint_fx.json"
with open(ck_path, "r") as f:
    checkpoint = json.load(f)

print(f"Loaded checkpoint with {len(checkpoint)} keys.\n")

recovery_records = []

# Instruments and timeframes
symbols = ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"]
timeframes = ["M1", "M5", "M15", "M30", "H1", "H4", "D1"]

for sym in symbols:
    for tf in timeframes:
        nat_ck_key = f"{sym}_native_{tf}"
        proc_path = f"data/v2/v2.1_expanded/processed/{sym}/native/{sym.lower()}_{tf.lower()}.parquet"
        raw_path = f"data/v2/v2.1_expanded/raw/{sym}/{tf}/{sym.lower()}_{tf.lower()}_native_raw.parquet"
        
        status = "PENDING"
        completed_rows = 0
        last_ckpt = "None"
        integrity = "N/A"
        
        if nat_ck_key in checkpoint:
            last_ckpt = f"Batch {checkpoint[nat_ck_key].get('batches', 'N/A')}"
            if os.path.exists(proc_path) and os.path.exists(raw_path):
                try:
                    meta_p = pq.read_metadata(proc_path)
                    meta_r = pq.read_metadata(raw_path)
                    if meta_p.num_rows == meta_r.num_rows == checkpoint[nat_ck_key]["rows"]:
                        status = "COMPLETED"
                        completed_rows = meta_p.num_rows
                        integrity = "VERIFIED (PARQUET VALID)"
                    else:
                        status = "INCONSISTENT"
                        integrity = f"MISMATCH: ck={checkpoint[nat_ck_key]['rows']}, proc={meta_p.num_rows}, raw={meta_r.num_rows}"
                except Exception as e:
                    status = "CORRUPTED"
                    integrity = str(e)
            else:
                status = "MISSING_FILES"
        
        # Check derived for M5-D1
        der_status = "N/A"
        if tf != "M1":
            der_ck_key = f"{sym}_derived_{tf}"
            der_path = f"data/v2/v2.1_expanded/processed/{sym}/derived_from_M1/{sym.lower()}_{tf.lower()}_derived.parquet"
            if der_ck_key in checkpoint and os.path.exists(der_path):
                der_status = f"COMPLETED ({checkpoint[der_ck_key]['rows']} rows)"
            else:
                der_status = "PENDING"

        recovery_records.append({
            "symbol": sym,
            "tf": tf,
            "status": status,
            "completed_rows": completed_rows,
            "last_ckpt": last_ckpt,
            "integrity": integrity,
            "derived_status": der_status,
            "proc_path": proc_path if os.path.exists(proc_path) else None
        })

print(f"{'Symbol':7s} | {'TF':3s} | {'Native Status':15s} | {'Rows':10s} | {'Last Ckpt':12s} | {'Derived Status':20s} | {'Integrity'}")
print("-" * 105)
for r in recovery_records:
    print(f"{r['symbol']:7s} | {r['tf']:3s} | {r['status']:15s} | {r['completed_rows']:10,d} | {r['last_ckpt']:12s} | {r['derived_status']:20s} | {r['integrity']}")
