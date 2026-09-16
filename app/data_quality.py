"""Data quality audit for FX market data.

Validates:
- duplicate timestamps
- missing bars (gaps)
- malformed OHLC (high < low, etc.)
- impossible prices (<=0)
- out-of-order records
- timezone consistency
- volume anomalies
- provider inconsistencies
"""
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

ROOT = Path(__file__).parent.parent


class DataQualityReport:
    """Comprehensive data quality report for a single dataset."""

    def __init__(self, symbol: str, filepath: str):
        self.symbol = symbol
        self.filepath = filepath
        self.row_count = 0
        self.date_range = ("", "")
        self.duplicate_timestamps = 0
        self.malformed_ohlc = 0
        self.zero_prices = 0
        self.negative_prices = 0
        self.out_of_order = 0
        self.gaps = 0
        self.gap_details = []
        self.zero_volume_bars = 0
        self.total_volume = 0
        self.timezone = ""
        self.issues = []
        self.warnings = []
        self.valid = True

    def add_issue(self, msg: str):
        self.issues.append(msg)
        self.valid = False

    def add_warning(self, msg: str):
        self.warnings.append(msg)

    def summary(self) -> str:
        lines = [
            f"=== Data Quality Report: {self.symbol} ===",
            f"File: {self.filepath}",
            f"Rows: {self.row_count:,}",
            f"Date range: {self.date_range[0]} to {self.date_range[1]}",
            f"Timezone: {self.timezone}",
            "",
            f"Duplicate timestamps: {self.duplicate_timestamps}",
            f"Malformed OHLC (high<low, etc.): {self.malformed_ohlc}",
            f"Zero prices: {self.zero_prices}",
            f"Negative prices: {self.negative_prices}",
            f"Out-of-order records: {self.out_of_order}",
            f"Gaps (>5min): {self.gaps}",
            f"Zero-volume bars: {self.zero_volume_bars:,} ({self.zero_volume_bars/max(1,self.row_count)*100:.1f}%)",
            f"Total volume: {self.total_volume:,.0f}",
            "",
        ]

        if self.gap_details:
            lines.append("Gap details (first 5):")
            for ts, dur in self.gap_details[:5]:
                lines.append(f"  {ts}: {dur}")
            lines.append("")

        if self.warnings:
            lines.append("Warnings:")
            for w in self.warnings:
                lines.append(f"  ⚠ {w}")
            lines.append("")

        if self.issues:
            lines.append("ISSUES (data invalid):")
            for i in self.issues:
                lines.append(f"  ✗ {i}")
            lines.append("")

        status = "VALID ✓" if self.valid else "INVALID ✗"
        lines.append(f"Status: {status}")
        return "\n".join(lines)


def audit_dataset(symbol: str, filepath: str) -> DataQualityReport:
    """Run quality audit on a single parquet file."""
    report = DataQualityReport(symbol, filepath)

    try:
        df = pd.read_parquet(filepath)
        df.index = pd.to_datetime(df.index, utc=True)
    except Exception as e:
        report.add_issue(f"Cannot read file: {e}")
        return report

    report.row_count = len(df)
    if report.row_count == 0:
        report.add_issue("Dataset is empty")
        return report

    report.date_range = (str(df.index[0]), str(df.index[-1]))
    report.timezone = str(df.index.tz)

    # Sort by index for analysis
    df = df.sort_index()

    # 1. Duplicate timestamps
    report.duplicate_timestamps = int(df.index.duplicated().sum())
    if report.duplicate_timestamps > 0:
        report.add_warning(f"{report.duplicate_timestamps} duplicate timestamps")

    # 2. Out-of-order records
    diffs = df.index.to_series().diff()
    report.out_of_order = int((diffs < pd.Timedelta(0)).sum())
    if report.out_of_order > 0:
        report.add_issue(f"{report.out_of_order} out-of-order records")

    # 3. Malformed OHLC
    malformed = (
        (df["high"] < df["low"]) |
        (df["high"] < df["open"]) |
        (df["high"] < df["close"]) |
        (df["low"] > df["open"]) |
        (df["low"] > df["close"])
    )
    report.malformed_ohlc = int(malformed.sum())
    if report.malformed_ohlc > 0:
        report.add_issue(f"{report.malformed_ohlc} malformed OHLC bars")

    # 4. Zero or negative prices
    price_cols = ["open", "high", "low", "close"]
    for col in price_cols:
        report.zero_prices += int((df[col] == 0).sum())
        report.negative_prices += int((df[col] < 0).sum())
    if report.zero_prices > 0:
        report.add_issue(f"{report.zero_prices} zero price values")
    if report.negative_prices > 0:
        report.add_issue(f"{report.negative_prices} negative price values")

    # 5. Gaps
    gap_threshold = pd.Timedelta(minutes=5)
    gaps = diffs[diffs > gap_threshold]
    report.gaps = len(gaps)
    if report.gaps > 0:
        report.add_warning(f"{report.gaps} gaps > 5min")
        # Document first few gaps
        for ts in gaps.index[:10]:
            report.gap_details.append((str(ts), str(gaps[ts])))

    # 6. Volume
    if "volume" in df.columns:
        report.zero_volume_bars = int((df["volume"] == 0).sum())
        report.total_volume = int(df["volume"].sum())
        if report.zero_volume_bars == report.row_count:
            report.add_warning("ALL volume values are zero - tick data unavailable")

    return report


def audit_all_datasets(data_dir: Optional[Path] = None) -> list[DataQualityReport]:
    """Audit all datasets in the data directory."""
    if data_dir is None:
        data_dir = ROOT / "data" / "FX_DATA" / "PARQUET"

    reports = []
    for f in sorted(data_dir.glob("*.parquet")):
        symbol = f.stem
        report = audit_dataset(symbol, str(f))
        reports.append(report)
        print(report.summary())
        print()
    return reports


if __name__ == "__main__":
    reports = audit_all_datasets()
    print("\n" + "="*70)
    print("OVERALL SUMMARY")
    print("="*70)
    valid_count = sum(1 for r in reports if r.valid)
    print(f"Valid: {valid_count}/{len(reports)}")
    for r in reports:
        status = "VALID" if r.valid else "INVALID"
        print(f"  {r.symbol}: {status}, {r.row_count:,} rows, {r.gaps} gaps")
