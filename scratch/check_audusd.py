import json

with open("data/v2/v2.1_expanded/manifest_fx_expanded.json", "r") as f:
    mf = json.load(f)

s_data = mf["summary"]["AUDUSD"]
print("AUDUSD Native:")
for tf, n_info in s_data["native"].items():
    print(f"  {tf:4s}: rows={n_info['rows']:9,d} | first={n_info['first_utc']} | last={n_info['last_utc']} | qc={n_info['qc_status']}")
print("AUDUSD Derived:")
for tf, d_info in s_data["derived"].items():
    print(f"  {tf:4s}: rows={d_info['rows']:9,d} | first={d_info['first_utc']} | last={d_info['last_utc']}")
print("AUDUSD Parity:")
for tf, c_info in s_data["comparison"].items():
    print(f"  {tf:4s}: overlap={c_info['common_overlap_bars']:9,d} | matches={c_info['exact_matching_bars']:9,d} ({c_info['exact_match_percentage']:.4f}%) | discrepant={c_info['discrepant_bars']:5,d} | nat_only={c_info['native_only_bars']:7,d} | der_only={c_info['derived_only_bars']:7,d}")
