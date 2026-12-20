import pyarrow.parquet as pq
import numpy as np
import time

p = "data/v2/v2.1_expanded/extensions/USDCHF/processed/complete_native/usdchf_m5_complete.parquet"
p_der = "data/v2/v2.1_expanded/extensions/USDCHF/processed/complete_derived_from_M1/usdchf_m5_complete_derived.parquet"

t0 = time.time()
tbl_nat = pq.read_table(p)
tbl_der = pq.read_table(p_der)

print(f"Read tables: {tbl_nat.num_rows:,} nat, {tbl_der.num_rows:,} der")

# Convert columns using to_numpy
nat_ts = tbl_nat["timestamp_utc"].to_numpy(zero_copy_only=False)
nat_o = tbl_nat["open"].to_numpy()
nat_h = tbl_nat["high"].to_numpy()
nat_l = tbl_nat["low"].to_numpy()
nat_c = tbl_nat["close"].to_numpy()
nat_v = tbl_nat["volume"].to_numpy()

der_ts = tbl_der["timestamp_utc"].to_numpy(zero_copy_only=False)
der_o = tbl_der["open"].to_numpy()
der_h = tbl_der["high"].to_numpy()
der_l = tbl_der["low"].to_numpy()
der_c = tbl_der["close"].to_numpy()
der_v = tbl_der["volume"].to_numpy()

del tbl_nat
del tbl_der

print(f"Arrays created in {time.time()-t0:.2f}s. Walking two pointers...")

price_tol = 0.00001 + 1e-7
i_nat, i_der = 0, 0
n_nat, n_der = len(nat_ts), len(der_ts)
matches = 0
overlap = 0

while i_nat < n_nat and i_der < n_der:
    tn = nat_ts[i_nat]
    td = der_ts[i_der]
    if tn == td:
        overlap += 1
        if abs(nat_o[i_nat] - der_o[i_der]) <= price_tol and \
           abs(nat_h[i_nat] - der_h[i_der]) <= price_tol and \
           abs(nat_l[i_nat] - der_l[i_der]) <= price_tol and \
           abs(nat_c[i_nat] - der_c[i_der]) <= price_tol:
            matches += 1
        i_nat += 1
        i_der += 1
    elif tn < td:
        i_nat += 1
    else:
        i_der += 1

print(f"Completed audit in {time.time()-t0:.2f}s: overlap={overlap:,}, matches={matches:,}")
