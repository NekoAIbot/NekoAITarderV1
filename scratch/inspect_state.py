import os
import json
import pyarrow.parquet as pq

ck_path = 'data/v2/v2.1_expanded/checkpoint_fx.json'
if os.path.exists(ck_path):
    with open(ck_path, 'r') as f:
        ck = json.load(f)
    print(f'CHECKPOINT KEYS ({len(ck)}):')
    for k, v in ck.items():
        print(f"  {k}: rows={v.get('rows')} first={v.get('first_utc')} last={v.get('last_utc')} qc={v.get('qc_status')}")
else:
    print('NO CHECKPOINT FILE FOUND AT', ck_path)

print('\nSCANNING DIRECTORIES IN data/v2/v2.1_expanded:')
for root, dirs, files in os.walk('data/v2/v2.1_expanded'):
    for f in sorted(files):
        p = os.path.join(root, f)
        sz = os.path.getsize(p)
        rows = 'N/A'
        if f.endswith('.parquet'):
            try:
                meta = pq.read_metadata(p)
                rows = meta.num_rows
            except Exception as e:
                rows = f'ERROR: {e}'
        print(f"{p} | size={sz} | rows={rows}")
