"""Dataset versioning and freshness tracking for Flux.

Records:
- provider
- symbol
- timeframe
- acquisition timestamp
- historical coverage (earliest/latest bar)
- source metadata
- validation status
"""
import json
import os
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
VERSION_FILE = DATA_DIR / "dataset_versions.json"

# Providers
PROVIDER_DUKASCOPY = "dukascopy"
PROVIDER_YFINANCE = "yfinance"
PROVIDER_CACHE = "cache"

# Freshness thresholds
FRESHNESS_WARNING_DAYS = 30
FRESHNESS_MAX_DAYS = 90


class DatasetVersion:
    """Tracks a single dataset version."""

    def __init__(
        self,
        provider: str,
        symbol: str,
        timeframe: str,
        filepath: str,
        earliest: str,
        latest: str,
        row_count: int,
        validation_status: str = "unchecked",
        metadata: Optional[dict] = None,
    ):
        self.provider = provider
        self.symbol = symbol
        self.timeframe = timeframe
        self.filepath = filepath
        self.earliest = earliest
        self.latest = latest
        self.row_count = row_count
        self.validation_status = validation_status
        self.metadata = metadata or {}
        self.acquired_at = datetime.now(timezone.utc).isoformat()
        self.version_id = self._compute_version_id()

    def _compute_version_id(self) -> str:
        """Compute a unique version ID from content hash."""
        content = f"{self.provider}:{self.symbol}:{self.timeframe}:{self.row_count}:{self.latest}"
        return hashlib.sha256(content.encode()).hexdigest()[:12]

    def to_dict(self) -> dict:
        return {
            "version_id": self.version_id,
            "provider": self.provider,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "filepath": self.filepath,
            "earliest": self.earliest,
            "latest": self.latest,
            "row_count": self.row_count,
            "validation_status": self.validation_status,
            "acquired_at": self.acquired_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DatasetVersion":
        v = cls(
            provider=d["provider"],
            symbol=d["symbol"],
            timeframe=d["timeframe"],
            filepath=d["filepath"],
            earliest=d["earliest"],
            latest=d["latest"],
            row_count=d["row_count"],
            validation_status=d.get("validation_status", "unchecked"),
            metadata=d.get("metadata", {}),
        )
        v.acquired_at = d.get("acquired_at", v.acquired_at)
        return v

    @property
    def latest_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.latest, tz="utc")

    @property
    def earliest_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.earliest, tz="utc")

    @property
    def age_days(self) -> float:
        """Days since the latest bar."""
        now = pd.Timestamp.now(tz="utc")
        return (now - self.latest_ts).total_seconds() / 86400

    @property
    def is_fresh(self) -> bool:
        return self.age_days <= FRESHNESS_WARNING_DAYS

    @property
    def is_stale(self) -> bool:
        return self.age_days > FRESHNESS_MAX_DAYS


class VersionRegistry:
    """Manages dataset versions."""

    def __init__(self, version_file: Optional[Path] = None):
        self.version_file = version_file or VERSION_FILE
        self.versions: dict[str, DatasetVersion] = {}
        self._load()

    def _load(self):
        if self.version_file.exists():
            with open(self.version_file) as f:
                data = json.load(f)
            for k, v in data.items():
                self.versions[k] = DatasetVersion.from_dict(v)

    def _save(self):
        self.version_file.parent.mkdir(parents=True, exist_ok=True)
        data = {k: v.to_dict() for k, v in self.versions.items()}
        with open(self.version_file, "w") as f:
            json.dump(data, f, indent=2, default=str)

    def register(self, version: DatasetVersion):
        key = f"{version.provider}:{version.symbol}:{version.timeframe}"
        self.versions[key] = version
        self._save()

    def get(self, provider: str, symbol: str, timeframe: str) -> Optional[DatasetVersion]:
        key = f"{provider}:{symbol}:{timeframe}"
        return self.versions.get(key)

    def get_all(self) -> list[DatasetVersion]:
        return list(self.versions.values())

    def get_latest_for_symbol(self, symbol: str) -> Optional[DatasetVersion]:
        versions = [v for v in self.versions.values() if v.symbol == symbol]
        if not versions:
            return None
        return max(versions, key=lambda v: v.latest_ts)

    def summary(self) -> dict:
        """Return a summary of all registered datasets."""
        result = {}
        for key, v in self.versions.items():
            result[key] = {
                "provider": v.provider,
                "symbol": v.symbol,
                "timeframe": v.timeframe,
                "earliest": v.earliest,
                "latest": v.latest,
                "row_count": v.row_count,
                "age_days": round(v.age_days, 1),
                "is_fresh": v.is_fresh,
                "is_stale": v.is_stale,
                "validation_status": v.validation_status,
                "version_id": v.version_id,
            }
        return result

    def validate_freshness(self, max_age_days: float = FRESHNESS_MAX_DAYS) -> list[str]:
        """Return list of stale dataset keys."""
        stale = []
        for key, v in self.versions.items():
            if v.age_days > max_age_days:
                stale.append(f"{key}: {v.age_days:.0f} days stale (max={max_age_days})")
        return stale


def scan_existing_data(registry: Optional[VersionRegistry] = None) -> VersionRegistry:
    """Scan existing parquet files and register them."""
    if registry is None:
        registry = VersionRegistry()

    fx_dir = DATA_DIR / "FX_DATA" / "PARQUET"
    if not fx_dir.exists():
        return registry

    for f in sorted(fx_dir.glob("*.parquet")):
        try:
            df = pd.read_parquet(f)
            df.index = pd.to_datetime(df.index, utc=True)
            df = df.sort_index()

            symbol = f.stem
            version = DatasetVersion(
                provider=PROVIDER_DUKASCOPY,
                symbol=symbol,
                timeframe="1m",
                filepath=str(f),
                earliest=str(df.index[0]),
                latest=str(df.index[-1]),
                row_count=len(df),
                validation_status="unchecked",
                metadata={"source": "dukascopy_m1_bid"},
            )
            registry.register(version)
            print(f"Registered {symbol}: {len(df):,} rows, {df.index[0].date()} to {df.index[-1].date()}")
        except Exception as e:
            print(f"Failed to scan {f}: {e}")

    return registry


if __name__ == "__main__":
    registry = scan_existing_data()
    print("\n=== DATASET REGISTRY SUMMARY ===")
    for key, info in registry.summary().items():
        fresh = "FRESH" if info["is_fresh"] else "STALE" if info["is_stale"] else "OK"
        print(f"  {key}: {info['row_count']:,} rows, latest={info['latest'][:10]}, age={info['age_days']}d [{fresh}]")
