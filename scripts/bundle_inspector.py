#!/usr/bin/env python3
"""Phase 1: Binary artifact inspection - string extraction and git history."""
import pickletools
import sys
from pathlib import Path
from collections import defaultdict

PROJECT = Path(__file__).resolve().parent.parent
BUNDLE = PROJECT / "models" / "production" / "fx_regime_models.joblib"

def main():
    with open(BUNDLE, "rb") as f:
        data = f.read()
    
    print(f"File: {BUNDLE}")
    print(f"Size: {len(data)} bytes")
    print()
    
    # Proper pickle string extraction using genops
    print("=== PICKLE STRING CONSTANTS ===")
    strings = []
    for i, (pos, opcode, arg) in enumerate(pickletools.genops(data)):
        try:
            opname = opcode.name
        except AttributeError:
            opname = str(opcode)
        
        if opname in (" SHORT_BINUNICODE", " BINUNICODE"):
            if isinstance(arg, bytes):
                try:
                    s = arg.decode("utf-8")
                    strings.append((pos, i, s))
                except:
                    pass
        elif opname in (" STRING", " UNICODE"):
            s = str(arg)
            strings.append((pos, i, s))
        elif opname in (" SHORT_BINSTRING", " BINSTRING"):
            if isinstance(arg, bytes):
                s = f"<binary {len(arg)}B: {arg[:60].hex()}>"
                strings.append((pos, i, s))
    
    print(f"Total string constants: {len(strings)}")
    print()
    
    # Show all strings, sorted by position
    strings.sort()
    for pos, op_idx, s in strings:
        if len(s) < 200:
            print(f"  @{pos} (op#{op_idx:3d}): {s!r}")
    
    print()
    
    # Feature name presence check
    print("=== FEATURE NAME PRESENCE ===")
    target_features = [
        "ret_1", "ret_3", "ret_12",
        "ma_8", "ma_21", "atr",
        "rsi", "macd", "macd_signal", "macd_hist",
        "bb_upper", "bb_lower", "volume_ratio",
    ]
    
    all_string_text = "\n".join(s for _, _, s in strings)
    
    for name in target_features:
        found = name in all_string_text
        count = all_string_text.count(name)
        print(f"  {name:20s}: {'FOUND' if found else 'NOT FOUND'} ({count} occurrences in string constants)")
    
    print()
    
    # Check for macd variants separately  
    for variant in ["macd", "macd_signal", "macd_hist"]:
        in_strings = variant in all_string_text
        in_raw_binary = data.count(variant.encode())
        print(f"  {variant:20s}: in_string_consts={in_strings}  in_raw_binary={in_raw_binary}")
    
    print()
    print("=== ALL UNIQUE STRINGS (< 100 chars) ===")
    unique = sorted(set(s for _, _, s in strings if len(s) < 100 and s.strip()))
    for s in unique:
        print(f"  {s!r}")
    
    print()
    print(f"Total unique strings: {len(unique)}")

if __name__ == "__main__":
    main()
