import json
import pyarrow.parquet as pq

nat_path = "data/v2/v2.1_expanded/processed/EURUSD/native/eurusd_m5.parquet"
der_path = "data/v2/v2.1_expanded/processed/EURUSD/derived_from_M1/eurusd_m5_derived.parquet"
rep_path = "data/v2/v2.1_expanded/processed/EURUSD/comparison/eurusd_comparison_report.json"

with open(rep_path, "r") as f:
    existing_rep = json.load(f)["M5"]

tbl_nat = pq.read_table(nat_path)
tbl_der = pq.read_table(der_path)

nat_ts = tbl_nat["timestamp_utc"].to_pylist()
nat_o = tbl_nat["open"].to_pylist()
nat_h = tbl_nat["high"].to_pylist()
nat_l = tbl_nat["low"].to_pylist()
nat_c = tbl_nat["close"].to_pylist()
nat_v = tbl_nat["volume"].to_pylist()

der_ts = tbl_der["timestamp_utc"].to_pylist()
der_o = tbl_der["open"].to_pylist()
der_h = tbl_der["high"].to_pylist()
der_l = tbl_der["low"].to_pylist()
der_c = tbl_der["close"].to_pylist()
der_v = tbl_der["volume"].to_pylist()

price_tol = 0.00001 + 1e-7

i_nat, i_der = 0, 0
n_nat, n_der = len(nat_ts), len(der_ts)
exact_matches = 0
discrepancies = []
common_overlap = 0
nat_only = 0
der_only = 0

while i_nat < n_nat and i_der < n_der:
    t_n = nat_ts[i_nat]
    t_d = der_ts[i_der]
    if t_n == t_d:
        common_overlap += 1
        no, nh, nl, nc, nv = nat_o[i_nat], nat_h[i_nat], nat_l[i_nat], nat_c[i_nat], nat_v[i_nat]
        do, dh, dl, dc, dv = der_o[i_der], der_h[i_der], der_l[i_der], der_c[i_der], der_v[i_der]
        o_diff = abs(no - do)
        h_diff = abs(nh - dh)
        l_diff = abs(nl - dl)
        c_diff = abs(nc - dc)
        if o_diff <= price_tol and h_diff <= price_tol and l_diff <= price_tol and c_diff <= price_tol:
            exact_matches += 1
        else:
            if len(discrepancies) < 10:
                discrepancies.append(t_n)
        i_nat += 1
        i_der += 1
    elif t_n < t_d:
        nat_only += 1
        i_nat += 1
    else:
        der_only += 1
        i_der += 1

nat_only += (n_nat - i_nat)
der_only += (n_der - i_der)

print("TWO-POINTER AUDIT:")
print(f"  Overlap: {common_overlap:,} (expected: {existing_rep['common_overlap_bars']:,})")
print(f"  Matches: {exact_matches:,} (expected: {existing_rep['exact_matching_bars']:,})")
print(f"  Nat-only: {nat_only:,} (expected: {existing_rep['native_only_bars']:,})")
print(f"  Der-only: {der_only:,} (expected: {existing_rep['derived_only_bars']:,})")

match = (common_overlap == existing_rep['common_overlap_bars'] and exact_matches == existing_rep['exact_matching_bars'])
print(f"EXACT MATCH TO EXISTING AUDIT: {match}")
