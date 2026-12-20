import json

p = "data/v2/v2.1_expanded/extensions/XAUUSD/manifest_gold_depth_extension.json"
with open(p, "r") as f:
    d = json.load(f)

print("Keys in gold manifest:", list(d.keys()))
print("Files sample:")
for k, v in list(d.get("files", {}).items())[:3]:
    print(f"  {k} -> type={type(v)}, val={v}")
