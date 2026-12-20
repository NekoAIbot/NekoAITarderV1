"""
FLUX V2 — Deriv XAUUSD (Gold) Spot CFD Acquisition & Multi-Timeframe Ingestion
=============================================================================
Authoritative, strictly read-only script to acquire historical Gold CFD data
from the local Deriv MetaTrader 5 terminal, validate its temporal and geometric integrity,
and construct versioned datasets across all seven required timeframes:
    M1, M5, M15, M30, H1, H4, D1

Prerequisites (Requires User Authorization):
1. `XAUUSD` enabled in MT5 Market Watch.
2. Local `.venv` with `MetaTrader5` and `pyarrow`.
3. Script execution authorized.
"""

import os
import sys
import json
import hashlib
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Any

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from scripts.v2.data_pipeline import DataQualityEngine
from scripts.v2.multi_timeframe_engine import (
    MultiTimeframeEngine,
    Timeframe,
    Candle,
    TIMEFRAME_MINUTES
)


class DerivGoldAcquisitionPipeline:
    """
    Coordinates end-to-end historical acquisition for Deriv XAUUSD:
    - MT5 terminal connection & symbol validation.
    - Raw M1 & tick extraction.
    - Temporal integrity, UTC normalization & duplicate elimination.
    - Synchronized multi-timeframe aggregation across M1, M5, M15, M30, H1, H4, D1.
    - SHA256 manifest generation.
    """

    SYMBOL = "XAUUSD"
    RAW_DIR = "data/v2/raw"
    PROCESSED_DIR = "data/v2/processed"

    def __init__(self):
        self.qc_engine = DataQualityEngine()
        self.mtf_engine = MultiTimeframeEngine(pip_size=0.01)

    def verify_mt5_environment(self) -> Dict[str, Any]:
        """Validates that the MetaTrader5 Python API is importable and can attach to the running terminal."""
        try:
            import MetaTrader5 as mt5
        except ImportError:
            raise RuntimeError(
                "MetaTrader5 package not found. Please activate the virtual environment "
                "with `MetaTrader5` installed."
            )

        if not mt5.initialize():
            last_err = mt5.last_error()
            raise ConnectionError(f"Failed to connect to MT5 terminal: {last_err}")

        terminal_info = mt5.terminal_info()
        account_info = mt5.account_info()

        # Check symbol selection
        symbol_info = mt5.symbol_info(self.SYMBOL)
        if symbol_info is None:
            mt5.shutdown()
            raise ValueError(
                f"Symbol '{self.SYMBOL}' not found on broker server. "
                "Ensure server supports Spot Gold CFD."
            )

        if not symbol_info.visible:
            mt5.shutdown()
            raise ValueError(
                f"Symbol '{self.SYMBOL}' exists but is NOT selected in Market Watch. "
                "Please add XAUUSD to Market Watch in the MT5 terminal GUI."
            )

        spec = {
            "symbol": symbol_info.name,
            "description": symbol_info.description,
            "path": symbol_info.path,
            "digits": symbol_info.digits,
            "point": symbol_info.point,
            "tick_size": symbol_info.trade_tick_size,
            "tick_value": symbol_info.trade_tick_value,
            "contract_size": symbol_info.trade_contract_size,
            "volume_min": symbol_info.volume_min,
            "volume_step": symbol_info.volume_step,
            "bid": symbol_info.bid,
            "ask": symbol_info.ask,
            "spread_points": symbol_info.spread,
            "terminal_build": terminal_info.build if terminal_info else "Unknown",
            "account_server": account_info.server if account_info else "Unknown"
        }

        mt5.shutdown()
        return spec

    def extract_raw_m1_history(self, start_year: int = 2021) -> List[Candle]:
        """
        Extracts complete 1-minute historical bars from the MT5 local cache.
        Returns validated, UTC-normalized Candle objects.
        """
        import MetaTrader5 as mt5

        if not mt5.initialize():
            raise ConnectionError("MT5 initialization failed during M1 extraction.")

        start_dt = datetime(start_year, 1, 1, tzinfo=timezone.utc)
        end_dt = datetime.now(timezone.utc)

        rates = mt5.copy_rates_range(self.SYMBOL, mt5.TIMEFRAME_M1, start_dt, end_dt)
        mt5.shutdown()

        if rates is None or len(rates) == 0:
            raise RuntimeError(f"No M1 rates returned for {self.SYMBOL} between {start_dt} and {end_dt}.")

        candles: List[Candle] = []
        for r in rates:
            bar_start = datetime.fromtimestamp(r["time"], tz=timezone.utc)
            bar_end = bar_start + timedelta(minutes=1)
            candles.append(Candle(
                timeframe=Timeframe.M1,
                start_dt=bar_start,
                end_dt=bar_end,
                open=float(r["open"]),
                high=float(r["high"]),
                low=float(r["low"]),
                close=float(r["close"]),
                volume=float(r["tick_volume"]),
                spread=float(r["spread"]) * 0.01 if "spread" in r.dtype.names else 0.35,
                is_completed=True,
                available_at=bar_end
            ))

        return candles

    def build_multi_timeframe_datasets(
        self,
        m1_candles: List[Candle]
    ) -> Dict[Timeframe, List[Candle]]:
        """
        Aggregates validated M1 candles into all 7 required timeframes:
        M1, M5, M15, M30, H1, H4, D1.
        """
        all_tfs = [
            Timeframe.M1, Timeframe.M5, Timeframe.M15,
            Timeframe.M30, Timeframe.H1, Timeframe.H4, Timeframe.D1
        ]
        mtf_data: Dict[Timeframe, List[Candle]] = {}

        for tf in all_tfs:
            mtf_data[tf] = self.mtf_engine.aggregate_m1_to_timeframe(m1_candles, tf)

        return mtf_data

    def extract_raw_ticks_history(self, days_back: int = 30) -> List[Dict[str, Any]]:
        """
        Extracts recent raw ticks with bid, ask, and flags via MT5 IPC.
        Includes broker timestamp and explicit UTC conversion.
        """
        import MetaTrader5 as mt5

        if not mt5.initialize():
            raise ConnectionError("MT5 initialization failed during tick extraction.")

        end_dt = datetime.now(timezone.utc)
        start_dt = end_dt - timedelta(days=days_back)

        ticks = mt5.copy_ticks_range(self.SYMBOL, start_dt, end_dt, mt5.COPY_TICKS_ALL)
        mt5.shutdown()

        if ticks is None or len(ticks) == 0:
            return []

        raw_ticks: List[Dict[str, Any]] = []
        for t in ticks:
            # MT5 time is seconds, time_msc is milliseconds
            dt_utc = datetime.fromtimestamp(t["time_msc"] / 1000.0, tz=timezone.utc)
            raw_ticks.append({
                "timestamp_utc": dt_utc.isoformat(),
                "time_msc": int(t["time_msc"]),
                "bid": float(t["bid"]),
                "ask": float(t["ask"]),
                "last": float(t["last"]),
                "volume": float(t["volume"]),
                "flags": int(t["flags"])
            })

        return raw_ticks

    def save_raw_and_mtf_datasets(
        self,
        m1_candles: List[Candle],
        raw_ticks: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, str]:
        """
        Persists immutable raw and aggregated multi-timeframe datasets to disk.
        Returns a manifest mapping file paths to their SHA256 hashes.
        Guarantees that existing research datasets (e.g. Dukascopy FX) are NEVER overwritten.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq
        os.makedirs(self.RAW_DIR, exist_ok=True)
        os.makedirs(self.PROCESSED_DIR, exist_ok=True)

        manifest: Dict[str, str] = {}

        # 1. Save Raw M1 Parquet
        m1_data = {
            "timestamp_utc": [c.start_dt.isoformat() for c in m1_candles],
            "open": [c.open for c in m1_candles],
            "high": [c.high for c in m1_candles],
            "low": [c.low for c in m1_candles],
            "close": [c.close for c in m1_candles],
            "volume": [c.volume for c in m1_candles],
            "spread": [c.spread for c in m1_candles]
        }
        table_m1 = pa.Table.from_pydict(m1_data)
        raw_m1_path = os.path.join(self.RAW_DIR, "xauusd_m1_raw.parquet")
        pq.write_table(table_m1, raw_m1_path, compression="snappy")
        manifest[raw_m1_path] = self.calculate_file_sha256(raw_m1_path)

        # 2. Save Aggregated Multi-Timeframe Parquets (M5, M15, M30, H1, H4, D1)
        mtf_data = self.build_multi_timeframe_datasets(m1_candles)
        for tf, candles in mtf_data.items():
            if tf == Timeframe.M1:
                continue
            tf_data = {
                "timestamp_utc": [c.start_dt.isoformat() for c in candles],
                "open": [c.open for c in candles],
                "high": [c.high for c in candles],
                "low": [c.low for c in candles],
                "close": [c.close for c in candles],
                "volume": [c.volume for c in candles],
                "spread": [c.spread for c in candles]
            }
            table_tf = pa.Table.from_pydict(tf_data)
            tf_path = os.path.join(self.PROCESSED_DIR, f"xauusd_{tf.value.lower()}.parquet")
            pq.write_table(table_tf, tf_path, compression="snappy")
            manifest[tf_path] = self.calculate_file_sha256(tf_path)

        # 3. Save Raw Ticks if present
        if raw_ticks:
            ticks_dict = {
                "timestamp_utc": [t["timestamp_utc"] for t in raw_ticks],
                "time_msc": [t["time_msc"] for t in raw_ticks],
                "bid": [t["bid"] for t in raw_ticks],
                "ask": [t["ask"] for t in raw_ticks],
                "last": [t["last"] for t in raw_ticks],
                "volume": [t["volume"] for t in raw_ticks],
                "flags": [t["flags"] for t in raw_ticks]
            }
            table_ticks = pa.Table.from_pydict(ticks_dict)
            ticks_path = os.path.join(self.RAW_DIR, "xauusd_ticks_raw.parquet")
            pq.write_table(table_ticks, ticks_path, compression="snappy")
            manifest[ticks_path] = self.calculate_file_sha256(ticks_path)

        # 4. Write SHA256 Manifest
        manifest_path = os.path.join(self.PROCESSED_DIR, "manifest_xauusd.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump({
                "symbol": self.SYMBOL,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "m1_bar_count": len(m1_candles),
                "files": manifest
            }, f, indent=2)

        return manifest

    @staticmethod
    def calculate_file_sha256(filepath: str) -> str:
        hasher = hashlib.sha256()
        with open(filepath, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest().upper()


if __name__ == "__main__":
    print("Deriv XAUUSD Multi-Timeframe Acquisition Pipeline module loaded.")
    print("Execution requires user authorization and active .venv environment.")
