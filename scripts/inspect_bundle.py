#!/usr/bin/env python3
"""Inspect the production model bundle structure."""
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
PROJECT_ROOT = Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

import joblib

bundle_path = Path("models/production/fx_regime_models.joblib")
print(f"Bundle: {bundle_path}")
print(f"Size: {bundle_path.stat().st_size} bytes")
print()

bundle = joblib.load(bundle_path)
print(f"Type: {type(bundle).__name__}")
print(f"Repr (first 200 chars): {repr(bundle)[:200]}")
print()

if isinstance(bundle, dict):
    print(f"Keys ({len(bundle)}): {sorted(bundle.keys())}")
    print()
    for k in sorted(bundle.keys()):
        v = bundle[k]
        t = type(v).__name__
        if isinstance(v, dict):
            print(f"  {k!r}: dict[{len(v)} items]")
            for sk in list(v.keys())[:10]:
                sv = v[sk]
                st = type(sv).__name__
                cls = getattr(sv, "__class__", None)
                mod = getattr(cls, "__module__", "?") if cls else "?"
                name = getattr(cls, "__name__", "?") if cls else "?"
                print(f"      {sk!r}: {st} [{mod}.{name}]")
            if len(v) > 10:
                print(f"      ... ({len(v)} total)")
        elif hasattr(v, "__len__") and not isinstance(v, str):
            print(f"  {k!r}: {t}[{len(v)} items]")
            for i, item in enumerate(v[:5]):
                it = type(item).__name__
                cls = getattr(item, "__class__", None)
                mod = getattr(cls, "__module__", "?") if cls else "?"
                name = getattr(cls, "__name__", "?") if cls else "?"
                print(f"      [{i}]: {it} [{mod}.{name}]")
            if len(v) > 5:
                print(f"      ... ({len(v)} total)")
        else:
            s = repr(v)
            print(f"  {k!r}: {t} = {s[:150]}")
        print()
elif hasattr(bundle, "__len__"):
    print(f"Length: {len(bundle)}")
    for i, item in enumerate(bundle[:5]):
        it = type(item).__name__
        cls = getattr(item, "__class__", None)
        mod = getattr(cls, "__module__", "?") if cls else "?"
        name = getattr(cls, "__name__", "?") if cls else "?"
        print(f"  [{i}]: {it} [{mod}.{name}]")
    if len(bundle) > 5:
        print(f"  ... ({len(bundle)} total)")
else:
    print(f"Not a container. Type: {type(bundle).__name__}")

print()
print("=== Checking specific keys ===")
for candidate in ["models", "model", "estimators", "regime_models", "model_dict"]:
    if isinstance(bundle, dict) and candidate in bundle:
        print(f"  {candidate!r}: PRESENT — {type(bundle[candidate]).__name__}")
    elif isinstance(bundle, dict):
        print(f"  {candidate!r}: ABSENT")
    else:
        print(f"  {candidate!r}: N/A (bundle not a dict)")
