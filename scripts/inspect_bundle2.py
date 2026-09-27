#!/usr/bin/env python3
"""Deep pickle scanner — understands FRAME, BINUNICODE, SHORT_BINUNICODE, GLOBAL."""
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

# Known opcode values for Python 3.x pickle protocol 4+
PROTO = 0x80
FRAME = 0x95
STOP = 0x2E  # '.' actually STOP is 0x2E? No — STOP is opcode '.', 0x2E

# Actually let me just use what we know: the pickle format
# PROTO 4 = 0x80 0x04
# FRAME = 0x95 followed by 8-byte length
# After the initial header, the rest is pickle ops

pos = 0

def read_le_int(n):
    global pos
    val = int.from_bytes(data[pos:pos+n], 'little')
    pos += n
    return val

def skip_to_next_op():
    """Skip FRAME bytes and whitespace."""
    global pos
    while pos < len(data):
        b = data[pos]
        if b == 0x95:  # FRAME
            length = struct.unpack('<Q', data[pos+1:pos+9])[0]
            pos += 9 + length
        elif b in (0x00, 0x0A, 0x0D, 0x20, 0x09):
            pos += 1
        else:
            break

print("=== Scanning for pickle opcodes (skipping FRAMEs) ===")
found = []
op_counts = {}

while pos < len(data):
    b = data[pos]
    op_counts[b] = op_counts.get(b, 0) + 1

    if b == 0x80:  # PROTO
        if pos + 1 < len(data):
            proto = data[pos + 1]
            found.append(f"PROTO {proto}")
            pos += 2
        else:
            break
    elif b == 0x95:  # FRAME — skip it
        if pos + 9 <= len(data):
            length = struct.unpack('<Q', data[pos+1:pos+9])[0]
            found.append(f"FRAME len={length}")
            pos += 9 + length
        else:
            break
    elif b == 0x8C:  # BINUNICODE — 4-byte little-endian length (Python 3.8+)
        if pos + 5 <= len(data):
            length = struct.unpack('<I', data[pos+1:pos+5])[0]
            if 0 < length < 10000 and pos + 5 + length <= len(data):
                try:
                    text = data[pos+5:pos+5+length].decode('utf-8')
                    if text.isprintable():
                        found.append(f"BINUNICODE({length}): {text!r}")
                except UnicodeDecodeError:
                    found.append(f"BINUNICODE({length}): <binary {length} bytes>")
            pos += 5 + max(length, 0)
        else:
            break
    elif b == 0x4C:  # SHORT_BINUNICODE — 1-byte length
        if pos + 2 <= len(data):
            length = data[pos+1]
            if 0 < length < 10000 and pos + 2 + length <= len(data):
                try:
                    text = data[pos+2:pos+2+length].decode('utf-8')
                    if text.isprintable():
                        found.append(f"SHORT_BINUNICODE({length}): {text!r}")
                except UnicodeDecodeError:
                    found.append(f"SHORT_BINUNICODE({length}): <binary {length} bytes>")
            pos += 2 + length
        else:
            break
    elif b == 0x64:  # GLOBAL: module\nname\n
        nl1 = data.find(b'\n', pos+1)
        if nl1 != -1 and nl1 < len(data):
            nl2 = data.find(b'\n', nl1+1)
            if nl2 != -1 and nl2 < len(data):
                mod = data[pos+1:nl1].decode('utf-8', errors='replace')
                name = data[nl1+1:nl2].decode('utf-8', errors='replace')
                found.append(f"GLOBAL: {mod}.{name}")
                pos = nl2 + 1
            else:
                pos += 1
        else:
            pos += 1
    elif b in (0x28, 0x29, 0x5B, 0x5D, 0x52, 0x51, 0x65, 0x66,
              0x67, 0x68, 0x69, 0x6A, 0x53, 0x50,
              0x60, 0x61, 0x62, 0x71, 0x72, 0x73,
              0x58, 0x59, 0x5A, 0x5E, 0x5F,
              0x7D, 0x7E, 0x7F,
              0x79):  # common pickle ops
        found.append(f"OP 0x{b:02x}")
        pos += 1
    elif 0x80 <= b <= 0x8F:
        # Unknown high byte — skip
        pos += 1
    elif b == 0x00 or b == 0x2E or b in (0x0A, 0x0D, 0x20):
        pos += 1
    else:
        # Unknown — skip
        pos += 1

print(f"Found {len(found)} opcodes/strings (showing first 80):")
for item in found[:80]:
    print(f"  {item}")
print(f"... ({len(found)} total)")
print()
print(f"Opcode byte distribution (non-zero count):")
for byte_val in sorted(op_counts.keys()):
    if op_counts[byte_val] > 0:
        ch = chr(byte_val) if 32 <= byte_val < 127 else '?'
        print(f"  0x{byte_val:02x} ({ch}): {op_counts[byte_val]}")
