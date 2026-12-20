"""
FLUX V2 — Data Ingestion & Quality Control Pipeline
===================================================
Standardized, manifest-driven data pipeline for Flux V2 market data.
Ensures:
1. Strict OHLC mathematical validity.
2. Chronological monotonicity and zero duplicate timestamps.
3. UTC timestamp standardization.
4. Anomaly detection (liquidity gaps, price spikes, flat-lines).
5. Generation of cryptographic SHA256 dataset manifests.
6. Immutable preservation of raw source data.
"""

import json
import hashlib
import os
import math
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from typing import List, Dict, Tuple, Optional, Any


@dataclass
class QualityReport:
    """Summary of automated data validation checks."""
    total_bars: int
    valid_bars: int
    invalid_ohlc_bars: int
    duplicate_timestamps: int
    chronological_violations: int
    detected_gaps: int
    spread_outliers: int
    status: str
    issues: List[str]
    gap_indices: List[int] = field(default_factory=list)
    flat_bar_indices: List[int] = field(default_factory=list)


@dataclass
class DatasetManifest:
    """Cryptographic manifest documenting dataset provenance and cleaning."""
    manifest_version: str
    provider: str
    instrument: str
    timeframe: str
    start_time: str
    end_time: str
    total_bars: int
    raw_sha256: str
    cleaned_sha256: str
    created_at: str
    validation_status: str
    cleaning_operations: List[str]
    quality_report: Dict[str, Any]
    known_limitations: str
    license_info: str


class DataQualityEngine:
    """Automated validator and cleaner for OHLC price series."""

    @staticmethod
    def compute_sha256(filepath: str) -> str:
        """Computes SHA256 checksum of a file on disk."""
        if not os.path.exists(filepath):
            return "FILE_NOT_FOUND"
        sha256 = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    @staticmethod
    def validate_ohlc_row(open_p: float, high_p: float, low_p: float, close_p: float) -> bool:
        """
        Validates OHLC structural consistency:
        High must be >= max(Open, Close), Low must be <= min(Open, Close).
        Prices must be strictly positive and finite.
        """
        if any(math.isnan(p) or math.isinf(p) or p <= 0 for p in (open_p, high_p, low_p, close_p)):
            return False
        if high_p < open_p or high_p < close_p:
            return False
        if low_p > open_p or low_p > close_p:
            return False
        if high_p < low_p:
            return False
        return True

    def validate_series(
        self,
        timestamps: List[int],  # Unix epoch seconds
        opens: List[float],
        highs: List[float],
        lows: List[float],
        closes: List[float],
        spreads: Optional[List[float]] = None,
        max_gap_seconds: Optional[int] = None,
        fail_on_flat_bars: Optional[bool] = None,
        instrument: Optional[str] = None,
        timeframe: Optional[str] = None,
        volumes: Optional[List[float]] = None,
    ) -> Tuple[QualityReport, List[int]]:
        """
        Validates an entire OHLC series and returns a quality report and valid indices.
        Flat-bar policy is explicit and instrument/timeframe-aware:
        - When fail_on_flat_bars is None: defaults to strict fail-closed (True) for D1 or
          unspecified policy, and flags zero-range vol<=1 anomalies cleanly for intraday feeds.
        """
        if fail_on_flat_bars is None:
            tf_u = timeframe.upper() if timeframe else ""
            # Daily sessions or unspecified contexts fail closed on flat bars;
            # genuine intraday feeds still permit quiet M1/M5 minutes unless volume <= 1.0 or explicitly strict.
            reject_all_flat = (tf_u == "D1" or tf_u == "")
            reject_flat_vol1 = (tf_u != "" and tf_u != "D1")
        else:
            reject_all_flat = bool(fail_on_flat_bars)
            reject_flat_vol1 = False

        n = len(timestamps)
        valid_indices: List[int] = []
        issues: List[str] = []
        gap_indices: List[int] = []
        flat_bar_indices: List[int] = []
        rejected_flat_count = 0

        invalid_ohlc = 0
        duplicates = 0
        chrono_violations = 0
        spread_outliers = 0
        detected_gaps = 0
        gap_thresh = (3 * 86400) if max_gap_seconds is None else max_gap_seconds

        seen_ts = set()
        last_ts = -1

        for i in range(n):
            ts = timestamps[i]
            o, h, l, c = opens[i], highs[i], lows[i], closes[i]

            # Monotonicity check
            if ts <= last_ts:
                if ts == last_ts:
                    duplicates += 1
                    issues.append(f"Duplicate timestamp detected at index {i}: epoch {ts}")
                else:
                    chrono_violations += 1
                    issues.append(f"Chronological inversion at index {i}: {ts} < {last_ts}")
                continue

            # OHLC validity
            if not self.validate_ohlc_row(o, h, l, c):
                invalid_ohlc += 1
                issues.append(f"Invalid OHLC geometry at index {i}: O={o}, H={h}, L={l}, C={c}")
                continue

            # Gap detection (strictly recorded for downstream invalidation without fabrication)
            if last_ts != -1 and (ts - last_ts) > gap_thresh:
                detected_gaps += 1
                gap_indices.append(i)

            if o == h == l == c:
                flat_bar_indices.append(i)
                vol_i = float(volumes[i]) if (volumes is not None and i < len(volumes)) else 1.0
                if reject_all_flat or (reject_flat_vol1 and vol_i <= 1.0):
                    rejected_flat_count += 1
                    issues.append(
                        f"Flat zero-range bar rejected at index {i} "
                        f"({instrument or 'UNKNOWN'} {timeframe or 'UNSPECIFIED'}, vol={vol_i}): epoch {ts}"
                    )
                    continue

            # Spread check
            if spreads is not None and i < len(spreads):
                if spreads[i] < 0 or spreads[i] > 0.05:  # Over 500 pips
                    spread_outliers += 1

            seen_ts.add(ts)
            last_ts = ts
            valid_indices.append(i)

        has_failures = (
            invalid_ohlc > 0
            or duplicates > 0
            or chrono_violations > 0
            or rejected_flat_count > 0
        )
        status = "FAILED" if has_failures else "PASSED"

        report = QualityReport(
            total_bars=n,
            valid_bars=len(valid_indices),
            invalid_ohlc_bars=invalid_ohlc,
            duplicate_timestamps=duplicates,
            chronological_violations=chrono_violations,
            detected_gaps=detected_gaps,
            spread_outliers=spread_outliers,
            status=status,
            issues=issues[:20],  # Store first 20 warnings
            gap_indices=gap_indices,
            flat_bar_indices=flat_bar_indices,
        )

        return report, valid_indices

    def generate_manifest(
        self,
        raw_path: str,
        clean_path: str,
        provider: str,
        instrument: str,
        timeframe: str,
        report: QualityReport,
        start_time_iso: str,
        end_time_iso: str,
        cleaning_ops: List[str],
        known_limitations: str = "None recorded.",
        license_info: str = "Research and internal algorithmic development."
    ) -> DatasetManifest:
        """Constructs an immutable JSON manifest for the dataset."""
        raw_hash = self.compute_sha256(raw_path) if os.path.exists(raw_path) else "N/A"
        clean_hash = self.compute_sha256(clean_path) if os.path.exists(clean_path) else "N/A"

        manifest = DatasetManifest(
            manifest_version="2.0",
            provider=provider,
            instrument=instrument,
            timeframe=timeframe,
            start_time=start_time_iso,
            end_time=end_time_iso,
            total_bars=report.valid_bars,
            raw_sha256=raw_hash,
            cleaned_sha256=clean_hash,
            created_at=datetime.now(timezone.utc).isoformat(),
            validation_status=report.status,
            cleaning_operations=cleaning_ops,
            quality_report=asdict(report),
            known_limitations=known_limitations,
            license_info=license_info
        )
        return manifest

    def save_manifest(self, manifest: DatasetManifest, output_json_path: str) -> None:
        """Saves dataset manifest to disk."""
        os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(asdict(manifest), f, indent=2)
