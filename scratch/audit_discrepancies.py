import os
import json

base = "data/v2/v2.1_expanded/processed"
symbols = ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"]

print("=" * 80)
print("FORENSIC AUDIT OF REPORTED PARITY DISCREPANCIES")
print("=" * 80)

for sym in symbols:
    rep_p = os.path.join(base, sym, "comparison", f"{sym.lower()}_comparison_report.json")
    if not os.path.exists(rep_p):
        print(f"No report for {sym}")
        continue
    with open(rep_p, "r") as f:
        rep = json.load(f)
    print(f"\n--- {sym} ---")
    for tf, data in rep.items():
        disc = data.get("sample_discrepancies", [])
        cnt = data.get("discrepant_bars", 0)
        overlap = data.get("common_overlap_bars", 0)
        matches = data.get("exact_matching_bars", 0)
        match_pct = data.get("exact_match_percentage", 0)
        nat_only = data.get("native_only_bars", 0)
        der_only = data.get("derived_only_bars", 0)
        print(f"[{tf:4s}] Overlap={overlap:,} | Matches={matches:,} ({match_pct:.4f}%) | Discrepant={cnt} | NatOnly={nat_only:,} | DerOnly={der_only:,}")
        if disc:
            for d in disc:
                print(f"       Mismatch at {d['timestamp']}:")
                print(f"         Native  OHLCV: {d['native_ohlc']}")
                print(f"         Derived OHLCV: {d['derived_ohlc']}")
                print(f"         Max Price Delta: {d['max_price_delta']} | Volume Delta: {d['volume_delta']}")
