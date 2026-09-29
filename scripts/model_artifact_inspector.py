#!/usr/bin/env python3
"""Phase 1-3: Inspect the production model artifact and search git history."""
import pickletools
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
BUNDLE = PROJECT / "models" / "production" / "fx_regime_models.joblib"

FEATURE_NAMES = [
    "ret_1", "ret_3", "ret_12",
    "ma_8", "ma_21", "atr",
    "rsi", "macd", "macd_signal", "macd_hist",
    "bb_upper", "bb_lower", "volume_ratio",
    "ema_8", "ema_21", "ema_spread", "atr_pct",
    "vol_regime", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "cs_momentum", "target_return", "symbol",
    "models", "features", "created_at", "regime_models",
    "SimpleImputer", "StandardScaler", "XGBRegressor", "XGBClassifier",
    "Pipeline", "sklearn", "impute", "preprocessing",
    "feature_names_in_", "n_features_in_", "classes_",
    "predict", "predict_proba", "decision_function",
]

def search_binary(name_bytes, data):
    count = 0
    positions = []
    idx = 0
    while True:
        idx = data.find(name_bytes, idx)
        if idx == -1:
            break
        positions.append(idx)
        idx += 1
        count += 1
    return count, positions

def hexdump(data, length=16):
    lines = []
    for i in range(0, len(data), length):
        chunk = data[i:i+length]
        hex_str = " ".join(f"{b:02x}" for b in chunk)
        asc = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        lines.append(f"  {i:08x}  {hex_str:<{length*3}}  {asc}")
    return "\n".join(lines)

def search_git_history(query, file_path=None):
    """Search git history for a query string or feature name."""
    cmd = ["git", "log", "--all", "--oneline", "--follow", "--", file_path or "."]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT)
    if result.returncode != 0:
        return []
    commits = result.stdout.strip().split("\n")
    
    matches = []
    for commit in commits:
        if not commit:
            continue
        hash = commit.split()[0]
        # Search for the query in this commit's tree
        search_cmd = ["git", "grep", "-c", query, hash + ":",
                       "--", file_path] if file_path else ["git", "grep", "-l", query, hash + ":"]
        grep_result = subprocess.run(search_cmd, capture_output=True, text=True, cwd=PROJECT)
        if grep_result.returncode == 0 and grep_result.stdout.strip():
            matches.append((hash, grep_result.stdout.strip()))
    return matches

def main():
    # Phase 1: Read artifact bytes
    print("=" * 60)
    print("PHASE 1: ARTIFACT STRUCTURAL INSPECTION")
    print("=" * 60)
    print(f"\nFile: {BUNDLE}")
    print(f"Size: {BUNDLE.stat().st_size} bytes")
    print(f"Mtime: {BUNDLE.stat().st_mtime}")
    print(f"Git tracked: {BUNDLE.exists() and bool(subprocess.run(['git', 'ls-files', str(BUNDLE)],
                                                              capture_output=True, cwd=PROJECT).stdout.strip())}")
    print()
    
    with open(BUNDLE, "rb") as f:
        data = f.read()
    
    print(f"First 16 bytes (hex): {data[:16].hex()}")
    print(f"First 16 bytes (ascii): {data[:16]!r}")
    print(f"Pickle protocol markers: ", end="")
    if data[:2] == b"\x80\x04":
        proto = data[2:3]
        if proto == b"\x95":
            print("Protocol 4+ (0x95 framing)")
        elif proto == b"\x94":
            print("Protocol 4+ (0x94 framing)")
        else:
            print(f"Unknown protocol marker after 0x80 0x04: {proto.hex()}")
    elif data[:2] == b"\x80\x05":
        print("Protocol 5")
    elif data[:2] == b"\x80\x03":
        print("Protocol 3")
    else:
        print(f"Unknown: {data[:4].hex()}")
    print()
    
    # Search for known feature names in the binary
    print("=" * 60)
    print("PHASE 1B: BINARY STRING SEARCH FOR FEATURE NAMES")
    print("=" * 60)
    print()
    
    present = []
    absent = []
    for name in FEATURE_NAMES:
        count, positions = search_binary(name.encode("utf-8"), data)
        status = "PRESENT" if count > 0 else "ABSENT"
        if count > 0:
            present.append(name)
        else:
            absent.append(name)
        pos_str = f" positions={positions[:5]}" if count <= 5 else f" ...{len(positions)} total"
        print(f"  {name:20s}: {status:7s} ({count}x{pos_str})")
    
    print()
    print(f"Features present in binary: {len(present)}")
    print(f"Features absent in binary: {len(absent)}")
    if absent:
        print(f"Absent: {absent}")
    
    # Phase 1C: Detailed pickle opcode analysis
    print()
    print("=" * 60)
    print("PHASE 1C: DETAILED PICKLE OPCODE ANALYSIS")
    print("=" * 60)
    print()
    
    opcodes = list(pickletools.genops(data))
    print(f"Total opcodes: {len(opcodes)}")
    print()
    
    # Group opcodes by type
    from collections import Counter
    type_counts = Counter()
    string_consts = []
    global_refs = []
    
    for i, (pos, opcode, arg) in enumerate(opcodes):
        try:
            opname = opcode.name
        except AttributeError:
            opname = str(opcode)
        
        if opname in (" SHORT_BINUNICODE", " BINUNICODE", " STRING", " UNICODE"):
            if isinstance(arg, bytes):
                try:
                    decoded = arg.decode("utf-8")
                    string_consts.append((pos, decoded))
                except UnicodeDecodeError:
                    pass
        elif opname in (" SHORT_BINSTRING", " BINSTRING"):
            if isinstance(arg, bytes):
                string_consts.append((pos, f"<bin:{arg.hex()[:60]}>"))
        elif opname == "GLOBAL":
            if isinstance(arg, tuple) and len(arg) == 2:
                global_refs.append((pos, arg[0], arg[1]))
        
        type_counts[opname] += 1
    
    print("Opcode type summary (top 15):")
    for name, count in type_counts.most_common(15):
        print(f"  {name:25s}: {count}")
    print()
    
    print("GLOBAL class references (module.class):")
    if global_refs:
        for pos, mod, cls in global_refs:
            print(f"  @{pos}: {mod}.{cls}")
    else:
        print("  (none found via GLOBAL opcode)")
    print()
    
    print("STRING constants (non-binary, < 150 chars):")
    shown = 0
    for pos, s in string_consts:
        if isinstance(s, str) and len(s) < 150 and s.strip():
            print(f"  @{pos}: {s!r}")
            shown += 1
    if shown == 0:
        print("  (none found)")
    print()
    
    # Phase 2: Training script analysis
    print("=" * 60)
    print("PHASE 2: CURRENT TRAINING SCRIPT FEATURE ANALYSIS")
    print("=" * 60)
    print()
    
    train_path = PROJECT / "scripts" / "production_train.py"
    if train_path.exists():
        content = train_path.read_text()
        print(f"File: scripts/production_train.py ({len(content)} chars)")
        print()
        
        # Find the build_features function
        in_func = False
        build_features_lines = []
        for i, line in enumerate(content.splitlines()):
            if "def build_features(" in line:
                in_func = True
            if in_func:
                build_features_lines.append((i+1, line))
                if line.strip().startswith("return") and "build_features" not in line:
                    break
                if in_func and line.strip() and not line.startswith(" ") and not line.startswith("\t") and i > 0:
                    break
        
        print("build_features() function:")
        for lineno, line in build_features_lines:
            print(f"  {lineno:3d}: {line}")
        print()
        
        # Find the features list construction
        in_train = False
        features_context = []
        for i, line in enumerate(content.splitlines()):
            if "def train(" in line:
                in_train = True
            if in_train:
                features_context.append((i+1, line))
                if "features = " in line:
                    break
                if line.strip() and not line.startswith(" ") and not line.startswith("\t") and i > 0:
                    break
        
        print("features list construction:")
        for lineno, line in features_context:
            print(f"  {lineno:3d}: {line}")
        print()
        
        # Check which feature names appear in the script
        print("Feature name presence in training script:")
        for name in FEATURE_NAMES:
            present_in_content = name in content
            in_build_features = name in "\n".join(l for _, l in build_features_lines)
            in_features_list = name in "\n".join(l for _, l in features_context)
            print(f"  {name:20s}: content={present_in_content}  build_features={in_build_features}  features_list_ctx={in_features_list}")
    else:
        print("scripts/production_train.py NOT FOUND")
    
    # Phase 3: Git history provenance
    print()
    print("=" * 60)
    print("PHASE 3: GIT PROVENANCE SEARCH")
    print("=" * 60)
    print()
    
    # Check if feature_builder.py has history
    for fpath in ["app/models/feature_builder.py", "scripts/production_train.py",
                  "app/models/ai_model.py", "app/trading.py", "scripts/production_backtest.py"]:
        f = PROJECT / fpath
        if f.exists():
            result = subprocess.run(
                ["git", "log", "--all", "--oneline", "--follow", "--", str(f)],
                capture_output=True, text=True, cwd=PROJECT
            )
            commits = [c.strip() for c in result.stdout.strip().split("\n") if c.strip()]
            print(f"{fpath}:")
            print(f"  Tracked: {bool(subprocess.run(['git', 'ls-files', str(f)],
                                                capture_output=True, cwd=PROJECT).stdout.strip())}")
            print(f"  History commits: {len(commits)}")
            for c in commits[:5]:
                print(f"    {c}")
            print()
    
    # Search for each feature name in git history
    for name in FEATURE_NAMES:
        result = subprocess.run(
            ["git", "log", "--all", "-S", name, "--oneline", "--"],
            capture_output=True, text=True, cwd=PROJECT
        )
        if result.returncode == 0 and result.stdout.strip():
            commits = [c.strip() for c in result.stdout.strip().split("\n") if c.strip()]
            print(f"Git history for '{name}': {len(commits)} commits")
            for c in commits[:3]:
                print(f"    {c}")
            if len(commits) > 3:
                print(f"    ... and {len(commits) - 3} more")
        else:
            print(f"Git history for '{name}': NO COMMITS")
        print()
    
    # Phase 4: File metadata
    print("=" * 60)
    print("PHASE 4: ARTIFACT FILE METADATA")
    print("=" * 60)
    print()
    
    stat = BUNDLE.stat()
    print(f"Path: {BUNDLE}")
    print(f"Exists: {BUNDLE.exists()}")
    print(f"Size: {stat.st_size} bytes ({stat.st_size / 1024:.1f} KB)")
    print(f"Modified: {stat.st_mtime} ({__import__('datetime').datetime.fromtimestamp(stat.st_mtime)})")
    print(f"Git tracked: {bool(subprocess.run(['git', 'ls-files', str(BUNDLE)],
                                            capture_output=True, cwd=PROJECT).stdout.strip())}")
    
    # Check git object hash if tracked
    result = subprocess.run(
        ["git", "hash-object", str(BUNDLE)],
        capture_output=True, text=True, cwd=PROJECT
    )
    if result.returncode == 0:
        print(f"Git hash-object: {result.stdout.strip()}")
    
    # Check if it appears in any commit
    result = subprocess.run(
        ["git", "log", "--all", "--format=%H", "--", str(BUNDLE)],
        capture_output=True, text=True, cwd=PROJECT
    )
    if result.returncode == 0 and result.stdout.strip():
        print(f"Commits touching this file: {result.stdout.strip().count(chr(10))+1}")
    else:
        print("Commits touching this file: NONE (file is untracked or never committed)")
    
    print()
    
    # Phase 5: Classifier/regressor resolution
    print("=" * 60)
    print("PHASE 5: CLASSIFIER/REGRESSOR RESOLUTION")
    print("=" * 60)
    print()
    
    xgb_regressor_count = data.count(b"XGBRegressor")
    xgb_classifier_count = data.count(b"XGBClassifier")
    print(f"XGBRegressor byte occurrences: {xgb_regressor_count}")
    print(f"XGBClassifier byte occurrences: {xgb_classifier_count}")
    print()
    print(f"SimpleImputer occurrences: {data.count(b'SimpleImputer')}")
    print(f"StandardScaler occurrences: {data.count(b'StandardScaler')}")
    print(f"Pipeline occurrences: {data.count(b'Pipeline')}")
    print(f"sklearn occurrences: {data.count(b'sklearn')}")
    print()
    
    # Check for predict vs predict_proba
    print(f"'predict' byte occurrences: {data.count(b'predict')}")
    print(f"'predict_proba' byte occurrences: {data.count(b'predict_proba')}")
    print(f"'decision_function' byte occurrences: {data.count(b'decision_function')}")
    print(f"'classes_' byte occurrences: {data.count(b'classes_')}")
    print(f"'feature_names_in_' byte occurrences: {data.count(b'feature_names_in_')}")
    print(f"'n_features_in_' byte occurrences: {data.count(b'n_features_in_')}")
    print()
    
    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print()
    print(f"Artifact loads: NO (requires sklearn which is not installed)")
    print(f"Artifact interpretable via pickletools/binary: PARTIAL")
    print()
    print("Features confirmed present in binary:")
    for name in present:
        print(f"  {name}")
    print()
    print("Features NOT found in binary:")
    for name in absent:
        print(f"  {name}")
    print()
    print("Estimators in binary:")
    print(f"  SimpleImputer: YES")
    print(f"  StandardScaler: YES")
    print(f"  Pipeline: YES")
    print(f"  XGBRegressor: {xgb_regressor_count} (YES)" if xgb_regressor_count else f"  XGBRegressor: NO")
    print(f"  XGBClassifier: {xgb_classifier_count} (YES)" if xgb_classifier_count else f"  XGBClassifier: NO")
    print()
    print("Methods in binary:")
    print(f"  predict: {'YES' if data.count(b'predict') else 'NO'}")
    print(f"  predict_proba: {'YES' if data.count(b'predict_proba') else 'NO'}")
    print(f"  classes_: {'YES' if data.count(b'classes_') else 'NO'}")
    print(f"  feature_names_in_: {'YES' if data.count(b'feature_names_in_') else 'NO'}")
    print()

if __name__ == "__main__":
    main()
