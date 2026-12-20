"""
FLUX V2.1 — Central Research Eligibility & Provenance Enforcer
==============================================================
Single authoritative enforcement gate consuming:
    data/v2/v2.1_expanded/forensic_audit/research_eligibility_spec.json

Guarantees (Fail-Closed):
-------------------------
1. Validates the JSON eligibility specification schema and cross-checks
   SHA256 hashes against authoritative FX/Gold extension manifests.
2. Verifies on-disk Parquet SHA256 checksums before exposing market bars.
3. Normalizes UTC timestamps strictly and rejects non-UTC, malformed,
   non-monotonic, or geometrically invalid OHLC records.
4. Enforces historical exclusions (pre-1999 FX M1-H4 backfill, pre-1987/1989
   flat D1 fixes, isolated flat vol=1 D1/M1 anomalies, Saturday D1 anomaly).
5. Distinguishes sparse-liquidity regimes (1999-2000 FX; AUDUSD 1999-2002;
   XAUUSD 2013-06-10..12) from full-density intraday history.
6. Removes right-edge INCOMPLETE_BUCKET bars per native/derived source track.
7. Detects and flags internal missing intervals and mid-session discontinuities
   without fabricating, forward-filling, or interpolating missing prices.
8. Aligns multi-timeframe series and synchronizes cross-asset horizons.
9. Retains cryptographic SourceProvenance and deterministic masks for all
   downstream feature, label, walk-forward, and inference consumers.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq


class EligibilityViolationError(RuntimeError):
    """Raised when eligibility spec, checksum, UTC, or causal boundaries fail."""


TF_SECONDS: Dict[str, int] = {
    "M1": 60,
    "M5": 300,
    "M15": 900,
    "M30": 1800,
    "H1": 3600,
    "H4": 14400,
    "D1": 86400,
}

PIP_SIZES: Dict[str, float] = {
    "XAUUSD": 0.01,
    "EURUSD": 0.0001,
    "GBPUSD": 0.0001,
    "AUDUSD": 0.0001,
    "USDCHF": 0.0001,
    "USDJPY": 0.01,
}

ANNUALIZATION_BARS_PER_YEAR: Dict[str, int] = {
    "D1": 252,
    "H4": 252 * 6,
    "H1": 252 * 24,
    "M30": 252 * 48,
    "M15": 252 * 96,
    "M5": 252 * 288,
    "M1": 252 * 1440,
}

REQUIRED_TAXONOMY_LABELS = {
    "GENUINE_INTRADAY",
    "DAILY_RESOLUTION_BACKFILL",
    "GENUINE_DAILY",
    "SPARSE_INTRADAY",
    "INCOMPLETE_BUCKET",
    "MISSING_INTERVAL",
    "UNRESOLVED",
}

DEFAULT_SPEC_REL = "data/v2/v2.1_expanded/forensic_audit/research_eligibility_spec.json"
CANONICAL_REPO_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_GATE_SPEC_PATH = (CANONICAL_REPO_ROOT / DEFAULT_SPEC_REL).resolve()
PINNED_SPEC_VERSION = "FLUX_V2.1_ELIGIBILITY_SPEC_1.1"
PINNED_CANONICAL_SPEC_SHA256 = "9717F2F6740DAC69CD7D780451A3E804CA232D441EDC6B903F9DB8AD5BF17863"
ALLOWED_GATE_STATES = {"LOCKED", "UNLOCKED"}

CANONICAL_XAUUSD_CHARTER_REL = "data/v2/v2.1_expanded/forensic_audit/xauusd_research_experiment_charter.json"
CANONICAL_XAUUSD_CHARTER_PATH = (CANONICAL_REPO_ROOT / CANONICAL_XAUUSD_CHARTER_REL).resolve()
PINNED_XAUUSD_CHARTER_VERSION = "FLUX_V2.1_XAUUSD_RESEARCH_CHARTER_1.0"
PINNED_XAUUSD_RESEARCH_CHARTER_SHA256 = "C1AB7EC7F69D44EBD524B78477050613B009B8408AC191E390DB23CA3403E06E"
SCOPED_XAUUSD_OUTPUT_ROOT = (CANONICAL_REPO_ROOT / "research/v2/experiments/xauusd_v21_baseline").resolve()


@dataclass(frozen=True)
class SourceProvenance:
    """Immutable cryptographic provenance attached to loaded market series."""

    symbol: str
    timeframe: str
    track: str
    source_path: str
    sha256: str
    spec_version: str
    min_utc: datetime
    max_utc: datetime
    aligned_cutoff_utc: Optional[datetime]
    total_raw_rows: int
    eligible_rows: int
    sparse_rows: int
    discontinuity_count: int
    incomplete_trimmed_rows: int
    exclusion_reasons: Tuple[str, ...]
    pip_size: float


@dataclass
class EligibilityBundle:
    """Market data arrays paired with causal eligibility and discontinuity masks."""

    timestamps_utc: np.ndarray        # int64 epoch seconds (ascending UTC)
    opens: np.ndarray                 # float64
    highs: np.ndarray                 # float64
    lows: np.ndarray                  # float64
    closes: np.ndarray                # float64
    volumes: np.ndarray               # float64
    spreads: np.ndarray               # float64
    is_eligible: np.ndarray           # bool: True if bar is permitted for mode
    is_sparse_regime: np.ndarray      # bool: True inside documented sparse regime
    is_discontinuity: np.ndarray      # bool: True at first bar after gap/seam/exclusion
    is_incomplete_bucket: np.ndarray  # bool: True if bar belongs to unclosed bucket
    provenance: SourceProvenance

    def __len__(self) -> int:
        return int(len(self.timestamps_utc))

    def to_candles(self, completed_only: bool = True):
        """Converts bundle bars into MultiTimeframeEngine Candle instances."""
        from scripts.v2.multi_timeframe_engine import Candle, Timeframe

        tf_enum = Timeframe(self.provenance.timeframe)
        dur = timedelta(seconds=TF_SECONDS[self.provenance.timeframe])
        candles = []
        for i in range(len(self.timestamps_utc)):
            if completed_only and (self.is_incomplete_bucket[i] or not self.is_eligible[i]):
                continue
            start_dt = datetime.fromtimestamp(int(self.timestamps_utc[i]), tz=timezone.utc)
            end_dt = start_dt + dur
            candles.append(
                Candle(
                    timeframe=tf_enum,
                    start_dt=start_dt,
                    end_dt=end_dt,
                    open=float(self.opens[i]),
                    high=float(self.highs[i]),
                    low=float(self.lows[i]),
                    close=float(self.closes[i]),
                    volume=float(self.volumes[i]),
                    spread=float(self.spreads[i]),
                    is_completed=not bool(self.is_incomplete_bucket[i]),
                    available_at=None if self.is_incomplete_bucket[i] else end_dt,
                )
            )
        return candles


def _easter_sunday(year: int) -> date:
    """Computes Gregorian Easter Sunday using the Anonymous Gregorian algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    if month == 12:
        nxt = date(year + 1, 1, 1)
    else:
        nxt = date(year, month + 1, 1)
    last = nxt - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _observed_fixed(d: date) -> Set[date]:
    out = {d}
    if d.weekday() == 5:
        out.add(d - timedelta(days=1))
    elif d.weekday() == 6:
        out.add(d + timedelta(days=1))
    return out


def _global_scheduled_holidays(year: int) -> Set[date]:
    """Full-day Global OTC FX & Spot Gold holidays (New Year, Good Friday, Easter, Christmas)."""
    holidays: Set[date] = set()
    holidays |= _observed_fixed(date(year, 1, 1))
    holidays |= _observed_fixed(date(year + 1, 1, 1))
    holidays |= _observed_fixed(date(year, 12, 25))
    easter_sun = _easter_sunday(year)
    holidays.add(easter_sun - timedelta(days=2))
    holidays.add(easter_sun)
    return {d for d in holidays if d.year == year}


def _us_metals_holidays(year: int) -> Set[date]:
    """US Federal / COMEX Spot Gold early-close holiday dates (open Asia/London, early close >=16Z)."""
    holidays: Set[date] = set()
    if year >= 1986:
        holidays.add(_nth_weekday(year, 1, 0, 3))    # MLK Day
    holidays.add(_nth_weekday(year, 2, 0, 3))        # Presidents Day
    holidays.add(_last_weekday(year, 5, 0))          # Memorial Day
    if year >= 2021:
        holidays |= _observed_fixed(date(year, 6, 19))  # Juneteenth
    holidays |= _observed_fixed(date(year, 7, 4))    # Independence Day
    holidays.add(_nth_weekday(year, 9, 0, 1))        # Labor Day
    holidays.add(_nth_weekday(year, 11, 3, 4))       # Thanksgiving
    return {d for d in holidays if d.year == year}


def _scheduled_holidays(symbol: str, year: int) -> Set[date]:
    """
    Instrument-aware UTC scheduled holiday dates (full-day D1 holiday set).
    Global OTC FX & Metals: New Year (actual/observed), Good Friday, Easter Sunday, Christmas (actual/observed).
    XAUUSD D1 additionally honors US Federal/COMEX metals holidays (MLK, Presidents, Memorial,
    Juneteenth >= 2021, Independence Day, Labor Day, Thanksgiving).
    """
    holidays = _global_scheduled_holidays(year)
    if symbol.upper() == "XAUUSD":
        holidays |= _us_metals_holidays(year)
    return {d for d in holidays if d.year == year}


def _is_expected_scheduled_closure(symbol: str, tf: str, prev_ep: int, next_ep: int) -> bool:
    """
    Determines whether elapsed time between prev_ep and next_ep is fully explained by
    normal weekend closures and instrument-specific trading-session hours without missing sessions.
    """
    if next_ep <= prev_ep:
        return False
    prev_dt = datetime.fromtimestamp(int(prev_ep), tz=timezone.utc)
    next_dt = datetime.fromtimestamp(int(next_ep), tz=timezone.utc)
    span_sec = next_ep - prev_ep
    if span_sec > int(5.5 * 86400):
        return False

    sym_u = symbol.upper()
    years = {prev_dt.year, next_dt.year, prev_dt.year - 1, next_dt.year + 1}
    global_hols: Set[date] = set()
    us_metal_hols: Set[date] = set()
    eve_reopen_hols: Set[date] = set()
    good_fridays: Set[date] = set()
    for y in years:
        global_hols |= _global_scheduled_holidays(y)
        if sym_u == "XAUUSD":
            us_metal_hols |= _us_metals_holidays(y)
        # Delayed reopen (<08:00Z next morning) only applies to major full-day closures (Dec 25, Jan 1)
        eve_reopen_hols |= _observed_fixed(date(y, 1, 1))
        eve_reopen_hols |= _observed_fixed(date(y + 1, 1, 1))
        eve_reopen_hols |= _observed_fixed(date(y, 12, 25))
        good_fridays.add(_easter_sunday(y) - timedelta(days=2))

    if tf == "D1":
        days = (next_dt.date() - prev_dt.date()).days
        if days <= 1:
            return True
        # Historical pre-2000 daily convention stamped 5 weekly bars as Sun..Thu (normal Fri/Sat weekend)
        if prev_dt.year < 2000 and prev_dt.weekday() == 3 and next_dt.weekday() == 6 and days == 3:
            return True
        all_d1_hols = global_hols | us_metal_hols
        for offset in range(1, days):
            cur = prev_dt.date() + timedelta(days=offset)
            if cur.weekday() in (5, 6) or cur in all_d1_hols:
                continue
            return False
        return True

    # Intraday M1..H4: inspect the gap interval [prev_bar_end, next_dt)
    tf_sec = TF_SECONDS[tf]
    gap_start = prev_dt + timedelta(seconds=tf_sec)
    if next_dt <= gap_start:
        return True

    # Build closed UTC intervals overlapping [gap_start, next_dt)
    def _in_closed_session(ts_dt: datetime) -> bool:
        d = ts_dt.date()
        wd = ts_dt.weekday()
        hr = ts_dt.hour
        # Normal OTC weekend closure: Fri >= 20:00Z through Sunday 23:59Z
        if wd == 5 or wd == 6:
            return True
        if wd == 4 and hr >= 20:
            return True
        # Global full-day OTC holidays (New Year, Good Friday, Easter Sunday, Christmas)
        if d in global_hols:
            return True
        # XAUUSD US Federal / COMEX holidays trade Asian/London hours and close early >=16:00Z (not whole day)
        if sym_u == "XAUUSD" and d in us_metal_hols and hr >= 16:
            return True
        # Thu >= 20:00Z into Good Friday
        if (d + timedelta(days=1)) in good_fridays and hr >= 20:
            return True
        # Christmas Eve / NYE early close >= 16:00Z
        if (d + timedelta(days=1)) in eve_reopen_hols and hr >= 16:
            return True
        # Delayed post-Christmas / post-New-Year reopen <08:00Z ONLY when gap started before d
        # (never masks morning outages after a post-holiday session has already opened on date d)
        if prev_dt.date() < d and (d - timedelta(days=1)) in eve_reopen_hols and hr < 8:
            return True
        # Daily XAUUSD rollover maintenance (21:00..23:00 UTC)
        if sym_u == "XAUUSD" and hr in (21, 22):
            return True
        return False

    # Sample every 30 minutes across [gap_start, next_dt)
    probe = gap_start
    step = timedelta(minutes=30)
    while probe < next_dt:
        if not _in_closed_session(probe):
            return False
        probe += step
    return True


def _parse_utc_iso(iso_str: str) -> int:
    """Strictly parses an explicit UTC ISO timestamp string to epoch seconds."""
    if not isinstance(iso_str, str) or not (iso_str.endswith("+00:00") or iso_str.endswith("Z")):
        raise EligibilityViolationError(f"Non-UTC or invalid ISO timestamp: {iso_str!r}")
    norm = iso_str[:-1] + "+00:00" if iso_str.endswith("Z") else iso_str
    dt = datetime.fromisoformat(norm)
    if dt.tzinfo is None or dt.utcoffset() != timedelta(0):
        raise EligibilityViolationError(f"Timestamp must have UTC offset +00:00: {iso_str!r}")
    return int(dt.timestamp())


def _parse_utc_array(ts_arrow_col) -> np.ndarray:
    """Vectorized strict UTC ISO-8601 parser via PyArrow compute."""
    if len(ts_arrow_col) == 0:
        return np.empty(0, dtype=np.int64)

    has_utc_offset = pc.or_(
        pc.ends_with(ts_arrow_col, "+00:00"),
        pc.ends_with(ts_arrow_col, "Z"),
    )
    if not pc.all(has_utc_offset).as_py():
        raise EligibilityViolationError("Dataset contains non-UTC or timezone-naive timestamps.")

    ts_naive19 = pc.utf8_slice_codeunits(ts_arrow_col, 0, 19)
    try:
        epochs = pc.strptime(ts_naive19, format="%Y-%m-%dT%H:%M:%S", unit="s").cast("int64")
    except Exception as exc:
        raise EligibilityViolationError(f"Malformed timestamp_utc format encountered: {exc}") from exc

    return epochs.to_numpy(zero_copy_only=False)


class EligibilityEnforcer:
    """Central fail-closed dataset loader and historical eligibility enforcer."""

    def __init__(
        self,
        spec_path: Optional[str] = None,
        repo_root: Optional[str] = None,
        require_unlocked_gate: bool = False,
        verify_manifests_on_init: bool = True,
    ):
        self.repo_root = (
            Path(repo_root).resolve()
            if repo_root
            else Path(__file__).resolve().parents[2]
        )
        sp = Path(spec_path) if spec_path else CANONICAL_GATE_SPEC_PATH
        if not sp.is_absolute():
            sp = self.repo_root / sp
        sp_resolved = sp.resolve()
        if not sp_resolved.exists() or not sp_resolved.is_file():
            raise EligibilityViolationError(f"Eligibility spec not found or invalid file: {sp_resolved}")

        self.spec_path = sp_resolved
        self.spec_sha256 = self.compute_file_sha256(sp_resolved)
        if sp_resolved == CANONICAL_GATE_SPEC_PATH.resolve():
            if self.spec_sha256 != PINNED_CANONICAL_SPEC_SHA256:
                raise EligibilityViolationError(
                    f"Canonical eligibility spec integrity mismatch: expected={PINNED_CANONICAL_SPEC_SHA256}, "
                    f"actual={self.spec_sha256}"
                )

        try:
            self.spec: Dict[str, Any] = json.loads(sp_resolved.read_text(encoding="utf-8"))
        except Exception as exc:
            raise EligibilityViolationError(f"Failed to parse eligibility spec {sp_resolved}: {exc}") from exc

        self._validate_spec_schema()

        if require_unlocked_gate and self.spec.get("training_gate_status") != "UNLOCKED":
            raise EligibilityViolationError(
                f"Training gate is {self.spec.get('training_gate_status')!r}; training execution refused."
            )

        self.manifest_hashes: Dict[str, str] = {}
        if verify_manifests_on_init:
            self._load_and_cross_check_manifests()

    def _validate_spec_schema(self) -> None:
        if not isinstance(self.spec, dict):
            raise EligibilityViolationError("Eligibility spec root must be a JSON object.")
        required_top = {
            "spec_version",
            "training_gate_status",
            "taxonomies",
            "cross_asset_synchronization",
            "multi_timeframe_symbol_cutoffs",
            "datasets",
        }
        missing = sorted(required_top - set(self.spec.keys()))
        if missing:
            raise EligibilityViolationError(f"Eligibility spec missing required keys: {missing}")

        gate_state = self.spec.get("training_gate_status")
        if not isinstance(gate_state, str) or gate_state not in ALLOWED_GATE_STATES:
            raise EligibilityViolationError(
                f"Invalid or ambiguous training_gate_status={gate_state!r}; expected one of {sorted(ALLOWED_GATE_STATES)}."
            )
        spec_ver = self.spec.get("spec_version")
        if not isinstance(spec_ver, str) or not spec_ver.strip():
            raise EligibilityViolationError(f"Invalid spec_version={spec_ver!r}.")

        taxonomies = self.spec.get("taxonomies")
        if not isinstance(taxonomies, dict):
            raise EligibilityViolationError("Eligibility spec 'taxonomies' must be a dict.")
        labels = set(taxonomies.get("authenticity_labels", []))
        if not REQUIRED_TAXONOMY_LABELS.issubset(labels):
            raise EligibilityViolationError(
                f"Eligibility spec missing taxonomy labels: {sorted(REQUIRED_TAXONOMY_LABELS - labels)}"
            )

        datasets = self.spec["datasets"]
        if not isinstance(datasets, dict) or not datasets:
            raise EligibilityViolationError("Eligibility spec 'datasets' must be a non-empty dict.")

        for sym, tfs in datasets.items():
            if not isinstance(tfs, dict):
                raise EligibilityViolationError(f"Invalid datasets block for symbol {sym}")
            for tf, entry in tfs.items():
                if tf not in TF_SECONDS:
                    raise EligibilityViolationError(f"Unsupported timeframe {tf} in spec for {sym}")
                nat = entry.get("native_source") or {}
                sha = nat.get("sha256", "")
                if len(sha) != 64 or not nat.get("path"):
                    raise EligibilityViolationError(f"Malformed native_source checksum/path for {sym} {tf}")
                der = entry.get("derived_source")
                if tf != "M1" and der is not None:
                    if len(der.get("sha256", "")) != 64 or not der.get("path"):
                        raise EligibilityViolationError(f"Malformed derived_source checksum/path for {sym} {tf}")

    @classmethod
    def _verify_canonical_gate_spec(
        cls,
        spec_path: Optional[str] = None,
        repo_root: Optional[str] = None,
        require_unlocked_gate: bool = False,
        verify_manifests: bool = True,
    ) -> "EligibilityEnforcer":
        """
        Loads ONLY the pinned canonical specification for training-gate authorization decisions.
        Rejects arbitrary caller- or notebook-supplied specification paths or alternate repo roots,
        verifies the expected SHA256 digest and schema, and fails closed if missing/altered/ambiguous.
        """
        canonical_root = CANONICAL_REPO_ROOT.resolve()
        canonical_spec = CANONICAL_GATE_SPEC_PATH.resolve()

        if repo_root is not None:
            req_root = Path(repo_root).resolve()
            if req_root != canonical_root:
                raise EligibilityViolationError(
                    f"Arbitrary repo_root rejected for authorization decisions: {req_root} != {canonical_root}"
                )

        if spec_path is not None:
            req_sp = Path(spec_path)
            if not req_sp.is_absolute():
                req_sp = canonical_root / req_sp
            if req_sp.resolve() != canonical_spec:
                raise EligibilityViolationError(
                    f"Arbitrary caller-supplied specification paths are rejected for authorization: "
                    f"{req_sp.resolve()} != {canonical_spec}"
                )

        if canonical_spec.is_symlink():
            raise EligibilityViolationError(
                f"Ambiguous symlink authorization source rejected: {canonical_spec}"
            )
        if not canonical_spec.exists() or not canonical_spec.is_file():
            raise EligibilityViolationError(f"Canonical eligibility spec missing: {canonical_spec}")

        actual_sha = cls.compute_file_sha256(canonical_spec)
        if actual_sha != PINNED_CANONICAL_SPEC_SHA256:
            raise EligibilityViolationError(
                f"Canonical eligibility spec integrity mismatch: expected={PINNED_CANONICAL_SPEC_SHA256}, "
                f"actual={actual_sha}"
            )

        enf = cls(
            spec_path=str(canonical_spec),
            repo_root=str(canonical_root),
            require_unlocked_gate=require_unlocked_gate,
            verify_manifests_on_init=verify_manifests,
        )
        if enf.spec.get("spec_version") != PINNED_SPEC_VERSION:
            raise EligibilityViolationError(
                f"Canonical spec version mismatch: expected={PINNED_SPEC_VERSION!r}, actual={enf.spec.get('spec_version')!r}"
            )
        return enf

    @classmethod
    def check_spec_gate_status(
        cls,
        spec_path: Optional[str] = None,
        repo_root: Optional[str] = None,
    ) -> Tuple[str, Path]:
        """
        Re-reads ONLY the canonical pinned eligibility specification from disk and validates its
        integrity hash and schema. Rejects arbitrary caller/notebook-supplied spec_path overrides.
        """
        enf = cls._verify_canonical_gate_spec(
            spec_path=spec_path,
            repo_root=repo_root,
            require_unlocked_gate=False,
            verify_manifests=False,
        )
        return str(enf.spec["training_gate_status"]), enf.spec_path

    @classmethod
    def assert_training_authorized(
        cls,
        spec_path: Optional[str] = None,
        repo_root: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Fail-closed runtime authorization check executed at training & export boundaries.
        Always verifies the pinned canonical specification location, expected SHA256 digest,
        schema, manifests, and UNLOCKED state; rejects any mutable variable or path override.
        """
        enf = cls._verify_canonical_gate_spec(
            spec_path=spec_path,
            repo_root=repo_root,
            require_unlocked_gate=True,
            verify_manifests=True,
        )
        if enf.spec.get("training_gate_status") != "UNLOCKED":
            raise EligibilityViolationError(
                f"Training gate is {enf.spec.get('training_gate_status')!r}; training refused."
            )
        return enf.spec

    @classmethod
    def assert_scoped_research_experiment_authorized(
        cls,
        provenance: Optional[SourceProvenance],
        style: str,
        task_name: str,
        model_family: str,
        output_dir: str,
        charter_path: Optional[str] = None,
        spec_path: Optional[str] = None,
        repo_root: Optional[str] = None,
        verify_source_file_checksum: bool = True,
    ) -> Dict[str, Any]:
        """
        Fail-closed authorization boundary dedicated strictly to the pinned XAUUSD research
        experiment charter (`xauusd_research_experiment_charter.json`).

        Preserves `research_eligibility_spec.json` (`LOCKED`), `PINNED_CANONICAL_SPEC_SHA256`,
        `assert_training_authorized()`, `export_v2_champion()`, and all FX / execution blocks
        completely intact while binding research fitting strictly to XAUUSD native tracks,
        INTRADAY/LONG_HOLD styles, enumerated tasks, RandomForest, and research-only output paths.
        """
        # 1. Verify untouched canonical spec + manifest checksums independently
        enf = cls._verify_canonical_gate_spec(
            spec_path=spec_path,
            repo_root=repo_root,
            require_unlocked_gate=False,
            verify_manifests=True,
        )
        canonical_root = CANONICAL_REPO_ROOT.resolve()
        canonical_charter = CANONICAL_XAUUSD_CHARTER_PATH.resolve()

        if charter_path is not None:
            req_cp = Path(charter_path)
            if not req_cp.is_absolute():
                req_cp = canonical_root / req_cp
            if req_cp.resolve() != canonical_charter:
                raise EligibilityViolationError(
                    f"Arbitrary charter_path rejected for scoped research authorization: "
                    f"{req_cp.resolve()} != {canonical_charter}"
                )

        if canonical_charter.is_symlink():
            raise EligibilityViolationError(f"Ambiguous symlink research charter rejected: {canonical_charter}")
        if not canonical_charter.exists() or not canonical_charter.is_file():
            raise EligibilityViolationError(f"Pinned XAUUSD research charter missing: {canonical_charter}")

        actual_charter_sha = cls.compute_file_sha256(canonical_charter)
        if actual_charter_sha != PINNED_XAUUSD_RESEARCH_CHARTER_SHA256:
            raise EligibilityViolationError(
                f"XAUUSD research charter integrity mismatch: expected={PINNED_XAUUSD_RESEARCH_CHARTER_SHA256}, "
                f"actual={actual_charter_sha}"
            )

        try:
            charter = json.loads(canonical_charter.read_text(encoding="utf-8"))
        except Exception as exc:
            raise EligibilityViolationError(f"Corrupt research charter JSON: {exc}") from exc

        if charter.get("charter_version") != PINNED_XAUUSD_CHARTER_VERSION:
            raise EligibilityViolationError(
                f"Research charter version mismatch: {charter.get('charter_version')!r}"
            )
        if charter.get("bound_canonical_spec_sha256") != PINNED_CANONICAL_SPEC_SHA256:
            raise EligibilityViolationError("Research charter canonical spec hash binding mismatch.")
        if charter.get("allow_production_export") is not False or charter.get("allow_mt5_execution") is not False:
            raise EligibilityViolationError("Research charter must explicitly prohibit export and MT5 execution.")

        # 2. Enforce exact charter symbol, track, and provenance + manifest/disk hash
        prov = cls.validate_provenance(provenance, strict_pip_size=PIP_SIZES["XAUUSD"])
        sym = prov.symbol.upper()
        allowed_symbols = list(charter.get("allowed_symbols", []))
        if allowed_symbols != ["XAUUSD"] or sym != "XAUUSD":
            raise EligibilityViolationError(
                f"Scoped research charter authorizes XAUUSD only; got symbol={sym!r}, allowed={allowed_symbols!r}."
            )
        if prov.track not in charter.get("allowed_tracks", []):
            raise EligibilityViolationError(f"Track {prov.track!r} not permitted by research charter.")

        entry = enf.get_entry("XAUUSD", prov.timeframe)
        src_key = "derived_source" if prov.track == "complete_derived_from_M1" else "native_source"
        spec_src = entry.get(src_key)
        if not spec_src:
            raise EligibilityViolationError(f"Missing {src_key} spec entry for XAUUSD {prov.timeframe}.")
        rel_path = str(spec_src["path"]).replace("\\", "/")
        manifest_sha = enf.manifest_hashes.get(rel_path, "").upper()
        if not manifest_sha or manifest_sha != prov.sha256.upper() or manifest_sha != str(spec_src["sha256"]).upper():
            raise EligibilityViolationError(
                f"Dataset provenance/manifest SHA256 mismatch for XAUUSD {prov.timeframe} ({rel_path})."
            )
        if verify_source_file_checksum:
            disk_file = (canonical_root / rel_path).resolve()
            disk_sha = cls.compute_file_sha256(disk_file)
            if disk_sha != manifest_sha:
                raise EligibilityViolationError(
                    f"On-disk dataset SHA256 mismatch for {rel_path}: expected={manifest_sha}, actual={disk_sha}"
                )

        # 3. Enforce exact style, task, model family, and research-only output path
        style_u = str(style).upper()
        if style_u not in charter.get("allowed_styles", []):
            raise EligibilityViolationError(
                f"Style {style!r} rejected by research charter (allowed={charter.get('allowed_styles')})."
            )
        if task_name not in charter.get("allowed_tasks", []):
            raise EligibilityViolationError(
                f"Task {task_name!r} rejected by research charter."
            )
        allowed_models = list(charter.get("allowed_model_families", []))
        if allowed_models != ["RandomForest"] or model_family != "RandomForest":
            raise EligibilityViolationError(
                f"Model family {model_family!r} rejected by research charter (allowed={allowed_models})."
            )

        if not output_dir or not str(output_dir).strip():
            raise EligibilityViolationError("Scoped research authorization requires an explicit output_dir.")
        out_p = Path(output_dir)
        if not out_p.is_absolute():
            out_p = canonical_root / out_p
        if out_p.is_symlink():
            raise EligibilityViolationError(f"Symlink output directory rejected: {out_p}")
        resolved_out = out_p.resolve()
        allowed_out_root = SCOPED_XAUUSD_OUTPUT_ROOT
        if resolved_out != allowed_out_root and not resolved_out.is_relative_to(allowed_out_root):
            raise EligibilityViolationError(
                f"Output directory {resolved_out} outside permitted research root {allowed_out_root}."
            )
        for forbidden_dir in ("models", "config", "app"):
            if resolved_out.is_relative_to((canonical_root / forbidden_dir).resolve()):
                raise EligibilityViolationError(
                    f"Production/runtime directory rejected by research charter: {resolved_out}"
                )

        return charter

    @staticmethod
    def validate_provenance(provenance: Optional[SourceProvenance], strict_pip_size: Optional[float] = None) -> SourceProvenance:
        """Verifies that a SourceProvenance object is complete and cryptographically valid."""
        if provenance is None or not isinstance(provenance, SourceProvenance):
            raise EligibilityViolationError("Missing or invalid SourceProvenance for research operation.")
        if not provenance.symbol or not provenance.timeframe or not provenance.track:
            raise EligibilityViolationError(f"Incomplete SourceProvenance identity fields: {provenance}")
        if not provenance.sha256 or len(provenance.sha256) != 64:
            raise EligibilityViolationError(f"Missing or malformed SHA256 in SourceProvenance: {provenance.sha256!r}")
        if not provenance.spec_version:
            raise EligibilityViolationError("Missing spec_version in SourceProvenance.")
        if provenance.min_utc.tzinfo is None or provenance.min_utc.utcoffset() != timedelta(0):
            raise EligibilityViolationError(f"SourceProvenance min_utc is not UTC: {provenance.min_utc!r}")
        if provenance.max_utc.tzinfo is None or provenance.max_utc.utcoffset() != timedelta(0):
            raise EligibilityViolationError(f"SourceProvenance max_utc is not UTC: {provenance.max_utc!r}")
        if provenance.eligible_rows <= 0:
            raise EligibilityViolationError(f"SourceProvenance has zero eligible rows: {provenance}")
        if strict_pip_size is not None and abs(strict_pip_size - provenance.pip_size) > 1e-9:
            raise EligibilityViolationError(
                f"Configured pip_size={strict_pip_size} mismatches provenance pip_size={provenance.pip_size} for {provenance.symbol}."
            )
        return provenance

    def _load_and_cross_check_manifests(self) -> None:
        """Cross-checks spec checksums against authoritative disk manifests (fails closed if missing)."""
        manifest_rels = self.spec.get("manifest_references", [])
        if not manifest_rels:
            raise EligibilityViolationError("Eligibility spec missing 'manifest_references' list.")
        for rel in manifest_rels:
            mp = self.repo_root / rel
            if not mp.exists():
                raise EligibilityViolationError(f"Referenced manifest file missing: {mp}")
            try:
                m_data = json.loads(mp.read_text(encoding="utf-8"))
            except Exception as exc:
                raise EligibilityViolationError(f"Corrupt manifest file {mp}: {exc}") from exc
            files_map = m_data.get("files", {})
            for fp, meta in files_map.items():
                norm_key = fp.replace("\\", "/")
                sha = meta.get("sha256")
                if sha:
                    self.manifest_hashes[norm_key] = sha.upper()

        if not self.manifest_hashes:
            raise EligibilityViolationError("No manifest file checksums loaded from manifest_references.")

        for sym, tfs in self.spec["datasets"].items():
            for tf, entry in tfs.items():
                for src_key in ("native_source", "derived_source"):
                    src = entry.get(src_key)
                    if not src:
                        continue
                    rel_p = src["path"].replace("\\", "/")
                    if rel_p not in self.manifest_hashes:
                        raise EligibilityViolationError(
                            f"Dataset path absent from referenced manifests: {sym} {tf} ({rel_p})"
                        )
                    if self.manifest_hashes[rel_p] != src["sha256"].upper():
                        raise EligibilityViolationError(
                            f"Manifest/spec SHA256 mismatch for {sym} {tf} ({rel_p}): "
                            f"manifest={self.manifest_hashes[rel_p]} spec={src['sha256']}"
                        )

    @staticmethod
    def compute_file_sha256(filepath: Path) -> str:
        """Computes uppercase SHA256 digest of a file on disk."""
        if not filepath.exists():
            raise EligibilityViolationError(f"Dataset file missing: {filepath}")
        h = hashlib.sha256()
        with filepath.open("rb") as f:
            for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest().upper()

    def get_entry(self, symbol: str, timeframe: str) -> Dict[str, Any]:
        sym = symbol.upper()
        tf = timeframe.upper()
        if sym not in self.spec["datasets"]:
            raise EligibilityViolationError(f"Unknown instrument {symbol!r} not in eligibility spec.")
        if tf not in self.spec["datasets"][sym]:
            raise EligibilityViolationError(f"Unknown timeframe {timeframe!r} for {sym}.")
        return self.spec["datasets"][sym][tf]

    def select_source(
        self,
        symbol: str,
        timeframe: str,
        track: str = "auto",
    ) -> Tuple[str, Path, str, int]:
        """
        Deterministically selects native vs derived source track per policy.
        Returns (resolved_track_label, abs_path, expected_sha256, expected_rows).
        """
        entry = self.get_entry(symbol, timeframe)
        tf = timeframe.upper()
        rec_policy = entry["native_vs_derived_policy"]["recommended_source"]

        if track == "auto":
            use_derived = (tf != "M1") and ("complete_derived_from_M1" in rec_policy and "or" not in rec_policy)
        elif track == "native":
            use_derived = False
        elif track == "derived":
            if tf == "M1" or entry.get("derived_source") is None:
                raise EligibilityViolationError(f"Derived track unavailable for {symbol} {tf}.")
            use_derived = True
        else:
            raise EligibilityViolationError(f"Invalid track selector {track!r}; expected auto|native|derived.")

        if use_derived:
            src = entry["derived_source"]
            resolved_track = "complete_derived_from_M1"
        else:
            src = entry["native_source"]
            resolved_track = "processed_native" if "processed/" in src["path"] else "native"

        rel_p = src["path"].replace("\\", "/")
        abs_p = self.repo_root / rel_p
        return resolved_track, abs_p, src["sha256"].upper(), int(src["rows"])

    def load_eligible_series(
        self,
        symbol: str,
        timeframe: str,
        mode: str = "dense_intraday",
        track: str = "auto",
        aligned_cutoff_utc: Optional[str] = None,
        start_utc: Optional[str] = None,
        end_utc: Optional[str] = None,
        trim_incomplete: bool = True,
        verify_checksum: bool = True,
        max_gap_seconds: Optional[int] = None,
        filepath_override: Optional[str] = None,
    ) -> EligibilityBundle:
        """
        Loads a dataset file, verifies its checksum, enforces UTC & OHLC geometry,
        strips incomplete tail buckets, and builds downstream eligibility/gap masks.
        """
        sym = symbol.upper()
        tf = timeframe.upper()
        entry = self.get_entry(sym, tf)

        if mode == "daily" and tf != "D1":
            raise EligibilityViolationError(f"Mode 'daily' requires D1 timeframe, got {tf}.")
        if mode in ("dense_intraday", "all_genuine_intraday") and tf == "D1":
            raise EligibilityViolationError(f"Mode {mode!r} is for intraday M1-H4 timeframes, not D1.")
        if mode not in ("dense_intraday", "all_genuine_intraday", "daily"):
            raise EligibilityViolationError(f"Unsupported mode {mode!r}.")

        resolved_track, abs_path, expected_sha, expected_rows = self.select_source(sym, tf, track=track)
        if filepath_override is not None:
            abs_path = Path(filepath_override)
            if not abs_path.is_absolute():
                abs_path = self.repo_root / abs_path

        if verify_checksum:
            actual_sha = self.compute_file_sha256(abs_path)
            if actual_sha != expected_sha:
                raise EligibilityViolationError(
                    f"Checksum mismatch for {sym} {tf} ({abs_path}): "
                    f"expected={expected_sha} actual={actual_sha}"
                )
        elif not abs_path.exists():
            raise EligibilityViolationError(f"Dataset file missing: {abs_path}")

        # Optional pushdown window filters (never overrides full-file checksum above)
        pq_filters = []
        if start_utc is not None:
            pq_filters.append(("timestamp_utc", ">=", start_utc))
        effective_end = end_utc
        if aligned_cutoff_utc is not None:
            if effective_end is None or _parse_utc_iso(aligned_cutoff_utc) < _parse_utc_iso(effective_end):
                effective_end = aligned_cutoff_utc
        if effective_end is not None:
            pq_filters.append(("timestamp_utc", "<=", effective_end))

        cols = ["timestamp_utc", "open", "high", "low", "close", "volume", "spread"]
        tbl = pq.read_table(abs_path, columns=cols, filters=pq_filters if pq_filters else None)
        if filepath_override is None and not pq_filters and tbl.num_rows != expected_rows:
            raise EligibilityViolationError(
                f"Row count mismatch for {sym} {tf}: expected={expected_rows}, actual={tbl.num_rows}"
            )

        ts_epoch = _parse_utc_array(tbl["timestamp_utc"])
        opens = tbl["open"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        highs = tbl["high"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        lows = tbl["low"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        closes = tbl["close"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        volumes = tbl["volume"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        spreads = tbl["spread"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        del tbl

        n_raw = len(ts_epoch)
        if n_raw == 0:
            raise EligibilityViolationError(f"Loaded zero rows for {sym} {tf} under requested bounds.")

        if n_raw > 1 and np.any(ts_epoch[1:] <= ts_epoch[:-1]):
            raise EligibilityViolationError(f"Non-monotonic or duplicate timestamps detected in {sym} {tf}.")

        # Mathematical OHLC geometry & finiteness gate
        finite_pos = (
            np.isfinite(opens) & np.isfinite(highs) & np.isfinite(lows) & np.isfinite(closes)
            & (opens > 0.0) & (highs > 0.0) & (lows > 0.0) & (closes > 0.0)
        )
        valid_geom = (
            finite_pos
            & (highs >= np.maximum(opens, closes))
            & (lows <= np.minimum(opens, closes))
            & (highs >= lows)
        )
        if not np.all(valid_geom):
            bad_idx = int(np.where(~valid_geom)[0][0])
            raise EligibilityViolationError(
                f"Invalid OHLC geometry in {sym} {tf} at row {bad_idx} (ts={ts_epoch[bad_idx]})."
            )

        # 1. Incomplete right-edge bucket handling
        is_incomplete = np.zeros(n_raw, dtype=bool)
        track_is_derived = resolved_track == "complete_derived_from_M1"
        for pb in entry.get("partial_or_incomplete_right_edge_buckets", []):
            aff = pb.get("affected_source", "")
            applies = (
                (aff == "derived" and track_is_derived)
                or (aff == "derived_only_at_snapshot_cutoff" and track_is_derived)
                or (aff == "native" and not track_is_derived)
            )
            if applies:
                b_ts = _parse_utc_iso(pb["bucket_start_utc"])
                is_incomplete |= (ts_epoch == b_ts)

        incomplete_trimmed = 0
        if trim_incomplete and np.any(is_incomplete):
            keep = ~is_incomplete
            incomplete_trimmed = int(np.sum(is_incomplete))
            ts_epoch = ts_epoch[keep]
            opens = opens[keep]
            highs = highs[keep]
            lows = lows[keep]
            closes = closes[keep]
            volumes = volumes[keep]
            spreads = spreads[keep]
            is_incomplete = np.zeros(len(ts_epoch), dtype=bool)

        n = len(ts_epoch)
        if n == 0:
            raise EligibilityViolationError(f"No completed bars left after trimming incomplete tail for {sym} {tf}.")

        is_eligible = ~is_incomplete
        is_sparse = np.zeros(n, dtype=bool)
        is_discontinuity = np.zeros(n, dtype=bool)
        reasons: List[str] = []

        # 2. Apply excluded_intervals (backfill, flat D1 fixes, Saturday bar, flat M1 ticks)
        for ex in entry.get("excluded_intervals", []):
            s_ts = _parse_utc_iso(ex["start_utc"])
            e_ts = _parse_utc_iso(ex["end_utc"])
            mask = (ts_epoch >= s_ts) & (ts_epoch <= e_ts)
            if np.any(mask):
                is_eligible &= ~mask
                reasons.append(f"{ex['classification']}:{ex['start_utc'][:10]}..{ex['end_utc'][:10]}")

        # 2b. Instrument/timeframe-aware flat-bar screening: zero-range D1 bars are always ineligible
        if tf == "D1":
            flat_d1 = (opens == highs) & (highs == lows) & (lows == closes)
            if np.any(flat_d1):
                is_eligible &= ~flat_d1
                reasons.append("DYNAMIC_FLAT_D1_EXCLUDED")

        # 3. Apply sparse_liquidity_regimes
        for sp_reg in entry.get("sparse_liquidity_regimes", []):
            s_ts = _parse_utc_iso(sp_reg["start_utc"])
            e_ts = _parse_utc_iso(sp_reg["end_utc"])
            mask = (ts_epoch >= s_ts) & (ts_epoch <= e_ts)
            if np.any(mask):
                is_sparse |= mask
                if mode == "dense_intraday":
                    is_eligible &= ~mask
                    reasons.append(f"SPARSE_EXCLUDED_DENSE_MODE:{sp_reg['start_utc'][:10]}..{sp_reg['end_utc'][:10]}")

        # 4. Mark discontinuities from missing intervals, exclusion seams, and session-aware calendar gaps
        for gap in entry.get("internal_missing_intervals", []):
            if "from_utc" not in gap or "to_utc" not in gap:
                continue
            aff = gap.get("affected_source", "")
            applies = (
                (aff == "")
                or ("all" in aff)
                or (aff == "native" and not track_is_derived)
                or (aff == "derived_from_M1_only" and track_is_derived)
                or (aff == "native_M1_and_all_derived_M5_H4" and (tf == "M1" or track_is_derived))
            )
            if not applies:
                continue
            f_ts = _parse_utc_iso(gap["from_utc"])
            t_ts = _parse_utc_iso(gap["to_utc"])
            if n > 1:
                crossed = (ts_epoch[:-1] <= t_ts) & (ts_epoch[1:] >= t_ts) & (ts_epoch[:-1] <= f_ts)
                if np.any(crossed):
                    is_discontinuity[1:] |= crossed
                else:
                    idx_after = int(np.searchsorted(ts_epoch, t_ts, side="left"))
                    if 0 < idx_after < n and ts_epoch[idx_after - 1] < t_ts:
                        is_discontinuity[idx_after] = True

        # Transition from ineligible block to eligible bar:
        # Multi-bar regime/backfill exclusions always create a discontinuity reset; isolated 1-2 bar
        # holiday/Sunday flat ticks only reset if the bridged span is not a scheduled weekend/holiday closure.
        if n > 1:
            last_elig_idx = 0 if is_eligible[0] else -1
            excl_run = 0 if is_eligible[0] else 1
            for i in range(1, n):
                if not is_eligible[i]:
                    excl_run += 1
                    continue
                if not is_eligible[i - 1]:
                    if excl_run > 2 or last_elig_idx < 0:
                        is_discontinuity[i] = True
                    elif not _is_expected_scheduled_closure(sym, tf, int(ts_epoch[last_elig_idx]), int(ts_epoch[i])):
                        is_discontinuity[i] = True
                excl_run = 0
                last_elig_idx = i

        # Dynamic session-aware calendar discontinuity detection (never fabricates bars)
        tf_sec = TF_SECONDS[tf]
        if n > 1:
            dts = ts_epoch[1:] - ts_epoch[:-1]
            if max_gap_seconds is not None:
                is_discontinuity[1:] |= (dts > max_gap_seconds)
            else:
                dyn_breaks = dts > int(5.5 * 86400)
                thresh = 86400 if tf == "D1" else max(4 * tf_sec, 4 * 3600)
                suspect = np.where((dts > thresh) & (dts <= int(5.5 * 86400)))[0]
                for idx in suspect:
                    if not _is_expected_scheduled_closure(sym, tf, int(ts_epoch[idx]), int(ts_epoch[idx + 1])):
                        dyn_breaks[idx] = True
                is_discontinuity[1:] |= dyn_breaks

        prov = SourceProvenance(
            symbol=sym,
            timeframe=tf,
            track=resolved_track,
            source_path=str(abs_path),
            sha256=expected_sha,
            spec_version=self.spec["spec_version"],
            min_utc=datetime.fromtimestamp(int(ts_epoch[0]), tz=timezone.utc),
            max_utc=datetime.fromtimestamp(int(ts_epoch[-1]), tz=timezone.utc),
            aligned_cutoff_utc=(
                datetime.fromtimestamp(_parse_utc_iso(effective_end), tz=timezone.utc)
                if effective_end is not None
                else None
            ),
            total_raw_rows=n_raw,
            eligible_rows=int(np.sum(is_eligible)),
            sparse_rows=int(np.sum(is_sparse)),
            discontinuity_count=int(np.sum(is_discontinuity)),
            incomplete_trimmed_rows=incomplete_trimmed,
            exclusion_reasons=tuple(sorted(set(reasons))),
            pip_size=PIP_SIZES.get(sym, 0.0001),
        )

        return EligibilityBundle(
            timestamps_utc=ts_epoch,
            opens=opens,
            highs=highs,
            lows=lows,
            closes=closes,
            volumes=volumes,
            spreads=spreads,
            is_eligible=is_eligible,
            is_sparse_regime=is_sparse,
            is_discontinuity=is_discontinuity,
            is_incomplete_bucket=is_incomplete,
            provenance=prov,
        )

    def load_multi_timeframe_aligned(
        self,
        symbol: str,
        timeframes: Sequence[str] = ("M1", "M5", "M15", "M30", "H1", "H4", "D1"),
        intraday_mode: str = "dense_intraday",
        track: str = "auto",
        start_utc: Optional[str] = None,
        verify_checksum: bool = True,
    ) -> Dict[str, EligibilityBundle]:
        """
        Loads multiple timeframes for one symbol clamped strictly to their earliest
        shared completed endpoint (e.g., GBPUSD M1 Nov 20 vs higher-TF Nov 23).
        """
        sym = symbol.upper()
        cutoffs: List[int] = []
        sym_m1_cut = self.spec["multi_timeframe_symbol_cutoffs"].get(sym)
        if "M1" in [t.upper() for t in timeframes] and sym_m1_cut:
            cutoffs.append(_parse_utc_iso(sym_m1_cut))

        for tf in timeframes:
            tf_u = tf.upper()
            resolved_track, _, _, _ = self.select_source(sym, tf_u, track=track)
            entry = self.get_entry(sym, tf_u)
            src = entry["derived_source"] if resolved_track == "complete_derived_from_M1" else entry["native_source"]
            last_str = src["last_utc"]
            # If last bar of this track is partial Nov 23, clamp strictly before it
            partial_ts = {
                _parse_utc_iso(pb["bucket_start_utc"])
                for pb in entry.get("partial_or_incomplete_right_edge_buckets", [])
            }
            l_ep = _parse_utc_iso(last_str)
            if l_ep in partial_ts:
                l_ep -= 1
            cutoffs.append(l_ep)

        common_cutoff_dt = datetime.fromtimestamp(min(cutoffs), tz=timezone.utc).isoformat()
        bundles: Dict[str, EligibilityBundle] = {}
        for tf in timeframes:
            tf_u = tf.upper()
            m = "daily" if tf_u == "D1" else intraday_mode
            bundles[tf_u] = self.load_eligible_series(
                symbol=sym,
                timeframe=tf_u,
                mode=m,
                track=track,
                aligned_cutoff_utc=common_cutoff_dt,
                start_utc=start_utc,
                verify_checksum=verify_checksum,
            )
        return bundles

    def load_cross_asset_synchronized(
        self,
        symbols: Sequence[str],
        timeframe: str,
        mode: Optional[str] = None,
        track: str = "auto",
        start_utc: Optional[str] = None,
        verify_checksum: bool = True,
    ) -> Dict[str, EligibilityBundle]:
        """
        Loads a panel of instruments at a single timeframe, synchronized strictly to
        cross_asset_synchronization[timeframe] when XAUUSD is included (or min cutoff).
        """
        tf_u = timeframe.upper()
        if mode is None:
            mode = "daily" if tf_u == "D1" else "dense_intraday"

        syms_u = [s.upper() for s in symbols]
        sync_map = self.spec["cross_asset_synchronization"]["synchronized_cutoff_utc"]
        if "XAUUSD" in syms_u and tf_u in sync_map:
            cutoff_iso = sync_map[tf_u]
        else:
            last_eps = []
            for s in syms_u:
                rt, _, _, _ = self.select_source(s, tf_u, track=track)
                entry = self.get_entry(s, tf_u)
                src = entry["derived_source"] if rt == "complete_derived_from_M1" else entry["native_source"]
                last_eps.append(_parse_utc_iso(src["last_utc"]))
            cutoff_iso = datetime.fromtimestamp(min(last_eps), tz=timezone.utc).isoformat()

        return {
            s: self.load_eligible_series(
                symbol=s,
                timeframe=tf_u,
                mode=mode,
                track=track,
                aligned_cutoff_utc=cutoff_iso,
                start_utc=start_utc,
                verify_checksum=verify_checksum,
            )
            for s in syms_u
        }
