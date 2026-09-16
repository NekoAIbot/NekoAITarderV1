"""Data acquisition layer for Flux.

Supports multiple providers:
- Dukascopy (public tick data, no API key required)
- yfinance (no API key required)

Records provider, timestamp, and validation status for every fetch.
"""
import os
import time
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Optional, Callable

from app.data_versioning import (
    VersionRegistry, DatasetVersion,
    PROVIDER_DUKASCOPY, PROVIDER_YFINANCE, PROVIDER_CACHE,
)

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
RAW_FX_DIR = DATA_DIR / "raw" / "fx"
CACHE_DIR = DATA_DIR / "FX_DATA" / "PARQUET"


class DataAcquisitionError(Exception):
    pass


class DataFetcher:
    """Base class for data fetchers."""

    def __init__(self, version_registry: Optional[VersionRegistry] = None):
        self.registry = version_registry or VersionRegistry()

    def fetch(self, symbol: str, **kwargs) -> pd.DataFrame:
        raise NotImplementedError

    def _register(self, df: pd.DataFrame, provider: str, symbol: str, timeframe: str, filepath: str):
        """Register a dataset version."""
        version = DatasetVersion(
            provider=provider,
            symbol=symbol,
            timeframe=timeframe,
            filepath=filepath,
            earliest=str(df.index[0]),
            latest=str(df.index[-1]),
            row_count=len(df),
            validation_status="unchecked",
        )
        self.registry.register(version)


class DukascopyFetcher(DataFetcher):
    """Fetch tick data from Dukascopy public data feed.

    No API key required.
    """

    BASE_URL = "https://datafeed.dukascopy.com/datafeed"

    def __init__(self, version_registry: Optional[VersionRegistry] = None, max_workers: int = 5):
        super().__init__(version_registry)
        self.max_workers = max_workers

    def get_url(self, pair: str, year: int, month_zero: int, day: int, hour: int) -> str:
        return f"{self.BASE_URL}/{pair}/{year}/{month_zero:02d}/{day:02d}/{hour:02d}h_ticks.bi5"

    def download_hour(self, pair: str, year: int, month_zero: int, day: int, hour: int) -> Optional[pd.DataFrame]:
        """Download one hour of tick data."""
        import lzma
        import struct
        url = self.get_url(pair, year, month_zero, day, hour)
        try:
            r = requests.get(url, timeout=15)
            if r.status_code != 200:
                return None

            decompressed = lzma.decompress(r.content)
            rows = []
            for i in range(0, len(decompressed), 20):
                chunk = decompressed[i:i + 20]
                if len(chunk) < 20:
                    continue
                ms, bid, ask, bid_vol, ask_vol = struct.unpack(">I I I f f", chunk)
                rows.append([ms, bid / 100000, ask / 100000, bid_vol, ask_vol])

            if not rows:
                return None

            df = pd.DataFrame(rows, columns=["ms", "bid", "ask", "bid_vol", "ask_vol"])
            base_time = datetime(year, month_zero + 1, day, hour)
            df["datetime"] = base_time + pd.to_timedelta(df["ms"], unit="ms")
            df = df.set_index("datetime")
            return df
        except Exception:
            return None

    def fetch_month(self, pair: str, year: int, month_zero: int) -> Optional[pd.DataFrame]:
        """Fetch one month of tick data."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        start = datetime(year, month_zero + 1, 1)
        end = (start + pd.offsets.MonthEnd(1)).to_pydatetime() + timedelta(days=1)

        all_frames = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = []
            current = start
            while current < end:
                for hour in range(24):
                    futures.append(
                        executor.submit(
                            self.download_hour, pair, current.year, current.month - 1, current.day, hour
                        )
                    )
                current += timedelta(days=1)

            for f in as_completed(futures):
                df = f.result()
                if df is not None:
                    all_frames.append(df)

        if not all_frames:
            return None

        ticks = pd.concat(all_frames).sort_index()

        # Resample to 1-minute bars
        m1 = ticks["bid"].resample("1min").ohlc()
        m1["volume"] = ticks["bid_vol"].resample("1min").sum()
        m1 = m1.dropna()
        return m1

    def fetch(self, symbol: str, start_date: str = None, end_date: str = None, **kwargs) -> pd.DataFrame:
        """Fetch historical data for a symbol.

        Args:
            symbol: FX pair (e.g., 'EURUSD')
            start_date: YYYY-MM-DD
            end_date: YYYY-MM-DD

        Returns:
            DataFrame with OHLCV data.
        """
        if start_date is None:
            start_date = "2016-01-01"
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")

        start = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")

        all_frames = []
        current_year = start.year
        while current_year <= end.year:
            for month_zero in range(12):
                month_num = month_zero + 1
                if current_year == start.year and month_num < start.month:
                    continue
                if current_year == end.year and month_num > end.month:
                    continue

                print(f"  Fetching {symbol} {current_year}-{month_num:02d}...")
                df = self.fetch_month(symbol, current_year, month_zero)
                if df is not None:
                    all_frames.append(df)
                time.sleep(0.1)  # Rate limit
            current_year += 1

        if not all_frames:
            raise DataAcquisitionError(f"No data fetched for {symbol}")

        combined = pd.concat(all_frames).sort_index()
        return combined


class YFinanceFetcher(DataFetcher):
    """Fetch data from yfinance.

    No API key required.
    """

    def __init__(self, version_registry: Optional[VersionRegistry] = None):
        super().__init__(version_registry)

    def fetch(self, symbol: str, start_date: str = None, end_date: str = None, **kwargs) -> pd.DataFrame:
        """Fetch historical data from yfinance.

        Args:
            symbol: FX pair (e.g., 'EURUSD' becomes 'EURUSD=X')
            start_date: YYYY-MM-DD
            end_date: YYYY-MM-DD

        Returns:
            DataFrame with OHLCV data.
        """
        try:
            import yfinance as yf
        except ImportError:
            raise DataAcquisitionError("yfinance not installed")

        if start_date is None:
            start_date = "2016-01-01"
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")

        # Normalize symbol for yfinance
        yf_symbol = symbol
        if len(symbol) == 6 and not symbol.endswith("="):
            yf_symbol = f"{symbol}=X"

        ticker = yf.Ticker(yf_symbol)
        hist = ticker.history(start=start_date, end=end_date, interval="1d", timeout=30)

        if hist.empty:
            raise DataAcquisitionError(f"yfinance returned no data for {symbol}")

        df = hist[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.columns = ["open", "high", "low", "close", "volume"]
        df.index = pd.to_datetime(df.index, utc=True)
        df = df.sort_index()

        return df


class DataManager:
    """High-level interface for managing market data."""

    def __init__(self):
        self.registry = VersionRegistry()
        self.fetchers = {
            PROVIDER_DUKASCOPY: DukascopyFetcher(self.registry),
            PROVIDER_YFINANCE: YFinanceFetcher(self.registry),
        }

    def fetch_and_save(
        self,
        symbol: str,
        provider: str = PROVIDER_DUKASCOPY,
        filepath: Optional[Path] = None,
        **kwargs,
    ) -> pd.DataFrame:
        """Fetch data from a provider and save to parquet."""
        if provider not in self.fetchers:
            raise DataAcquisitionError(f"Unknown provider: {provider}")

        fetcher = self.fetchers[provider]
        df = fetcher.fetch(symbol, **kwargs)

        if df is None or df.empty:
            raise DataAcquisitionError(f"No data returned for {symbol}")

        if filepath is None:
            filepath = CACHE_DIR / f"{symbol}.parquet"

        filepath.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(filepath)

        self.registry.register(DatasetVersion(
            provider=provider,
            symbol=symbol,
            timeframe=kwargs.get("timeframe", "1m"),
            filepath=str(filepath),
            earliest=str(df.index[0]),
            latest=str(df.index[-1]),
            row_count=len(df),
            validation_status="unchecked",
        ))

        return df

    def load(self, symbol: str, timeframe: str = "1m") -> pd.DataFrame:
        """Load data for a symbol."""
        version = self.registry.get_latest_for_symbol(symbol)
        if version is None:
            # Try loading from cache directly
            filepath = CACHE_DIR / f"{symbol}.parquet"
            if not filepath.exists():
                raise FileNotFoundError(f"No data for {symbol}")
            df = pd.read_parquet(filepath)
            df.index = pd.to_datetime(df.index, utc=True)
            return df

        df = pd.read_parquet(version.filepath)
        df.index = pd.to_datetime(df.index, utc=True)
        return df

    def refresh(self, symbols: list[str], provider: str = PROVIDER_DUKASCOPY, **kwargs):
        """Refresh data for multiple symbols."""
        results = {}
        for symbol in symbols:
            try:
                df = self.fetch_and_save(symbol, provider=provider, **kwargs)
                results[symbol] = {"status": "ok", "rows": len(df), "latest": str(df.index[-1])}
            except Exception as e:
                results[symbol] = {"status": "error", "error": str(e)}
        return results

    def status(self) -> dict:
        """Return status of all registered datasets."""
        return self.registry.summary()

    def validate_freshness(self, max_age_days: float = 90) -> list[str]:
        """Return stale datasets."""
        return self.registry.validate_freshness(max_age_days)


if __name__ == "__main__":
    manager = DataManager()

    print("="*70)
    print("DATA ACQUISITION STATUS")
    print("="*70)
    print("\nRegistered datasets:")
    for key, info in manager.status().items():
        print(f"  {key}: {info['row_count']:,} rows, latest={info['latest'][:10]}, age={info['age_days']}d")

    stale = manager.validate_freshness()
    if stale:
        print("\nStale datasets:")
        for s in stale:
            print(f"  ⚠ {s}")
