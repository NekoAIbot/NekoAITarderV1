#!/usr/bin/env python3
"""Deep scan of the production model bundle — no heavy deps needed."""
import struct
import sys
from pathlib import Path

bp = Path("models/production/fx_regime_models.joblib")
print(f"File: {bp}")
print(f"Size: {bp.stat().st_size:,} bytes")
print(f"Python: {sys.version}")
print()

with open(bp, "rb") as f:
    data = f.read()

# Strategy: scan for all potentially interesting opcodes
# Focus on: BINUNICODE (0x8C), SHORT_BINUNICODE (0x4C),
# GLOBAL (0x64), PROTO (0x80), STACK_GLOBAL (0x53),
# and any printable ASCII runs

pos = 0
binstrings = []
globals_found = []
protos = []
op_counts = {}

while pos < len(data):
    b = data[pos]
    op_counts[b] = op_counts.get(b, 0) + 1

    if b == 0x80:  # PROTO
        if pos + 1 < len(data):
            protos.append(data[pos + 1])
        pos += 2
    elif b == 0x8C:  # BINUNICODE: 8-byte little-endian length
        if pos + 9 <= len(data):
            length = struct.unpack("<Q", data[pos + 1 : pos + 9])[0]
            if 0 < length < 5000 and pos + 9 + length <= len(data):
                try:
                    text = data[pos + 9 : pos + 9 + length].decode("utf-8")
                    if text.isprintable() and len(text) > 0:
                        binstrings.append(("BINUNICODE", text))
                except UnicodeDecodeError:
                    pass
            pos += 9 + length
        else:
            break
    elif b == 0x4C:  # SHORT_BINUNICODE: 1-byte length
        if pos + 2 <= len(data):
            length = data[pos + 1]
            if 0 < length < 5000 and pos + 2 + length <= len(data):
                try:
                    text = data[pos + 2 : pos + 2 + length].decode("utf-8")
                    if text.isprintable() and len(text) > 0:
                        binstrings.append(("SHORT_BINUNICODE", text))
                except UnicodeDecodeError:
                    pass
            pos += 2 + length
        else:
            break
    elif b == 0x64:  # GLOBAL: module\nname\n
        # Find first newline
        nl1 = data.find(b"\n", pos + 1)
        if nl1 != -1 and nl1 < len(data):
            nl2 = data.find(b"\n", nl1 + 1)
            if nl2 != -1 and nl2 < len(data):
                try:
                    mod = data[pos + 1 : nl1].decode("utf-8")
                    name = data[nl1 + 1 : nl2].decode("utf-8")
                    if mod or name:
                        globals_found.append(f"{mod}.{name}")
                except UnicodeDecodeError:
                    pass
                pos = nl2 + 1
            else:
                pos += 1
        else:
            pos += 1
    elif b in (0x0A, 0x0D, 0x20):  # whitespace — skip
        pos += 1
    elif 0x20 <= b < 0x7F:  # printable ASCII — skip (inside strings)
        pos += 1
    elif 0x80 <= b <= 0x8F:  # high bytes — skip by 1
        pos += 1
    else:
        pos += 1

print(f"PROTO versions seen: {set(protos)}")
print(f"Opcode byte distribution (top 15):")
for byte_val, count in sorted(op_counts.items(), key=lambda x: -x[1])[:15]:
    print(f"  0x{byte_val:02x} ({chr(byte_val) if 32 <= byte_val < 127 else '?'}): {count}")
print()

print(f"BINUNICODE strings ({len(binstrings)}):")
for typ, s in binstrings[:60]:
    print(f"  [{typ}] {s!r}")
print()

print(f"GLOBAL module.name pairs ({len(globals_found)}):")
for g in globals_found[:60]:
    print(f"  {g!r}")
