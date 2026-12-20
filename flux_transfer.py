"""Verify or copy selected market files to an owner-controlled encrypted mount."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def verify(path, record):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != record["sha256"] or path.stat().st_size != record["bytes"]:
        raise ValueError(f"Integrity failure in {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--copy-to", type=Path)
    parser.add_argument("--scope", choices=["gold", "market", "inventory"], default="gold")
    args = parser.parse_args()
    root = args.root.resolve()
    dest = args.copy_to.resolve() if args.copy_to else None
    if dest and (args.scope == "inventory" or dest.is_relative_to(root)):
        parser.error("Use a separate encrypted destination and a market scope")
    manifest = json.loads((root / "FLUX_DATASET_MANIFEST.json").read_text())
    selected = []
    for record in manifest["files"]:
        name = record["path"]
        if args.scope != "inventory":
            if not name.startswith("data/") or not name.endswith((".zip", ".parquet")):
                continue
            if args.scope == "gold" and not (
                name.startswith("data/v2/v2.1_expanded/processed/XAUUSD/native/")
                or name.startswith("data/v2/v2.1_expanded/extensions/XAUUSD/processed/complete_native/")
            ):
                continue
        selected.append(record)
    expected = {"gold": 9, "market": manifest["market"]["count"]}
    if not selected or len(selected) != expected.get(args.scope, len(selected)):
        raise ValueError("Incomplete inventory")
    for record in selected:
        name = record["path"]
        src = (root / name).resolve()
        if not src.is_relative_to(root):
            raise ValueError("Unsafe source")
        verify(src, record)
        if dest:
            out = (dest / name).resolve()
            if not out.is_relative_to(dest):
                raise ValueError("Unsafe destination")
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists():
                with src.open("rb") as reader, out.open("xb") as writer:
                    shutil.copyfileobj(reader, writer, 1024 * 1024)
            verify(out, record)
    print("Verified", len(selected), "files,", sum(r["bytes"] for r in selected), "bytes")


if __name__ == "__main__":
    main()
