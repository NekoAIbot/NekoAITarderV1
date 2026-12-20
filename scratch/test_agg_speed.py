"""
Verify streaming aggregation speed and memory
"""
import sys
import os
import time
from datetime import datetime, timezone, timedelta
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.v2.multi_timeframe_engine import (
    MultiTimeframeEngine,
    Timeframe,
    Candle,
    TIMEFRAME_MINUTES
)

def test():
    # Load existing native M1 (1.5M bars) to test chunked aggregation
    p = "data/v2/v2.1_expanded/processed/XAUUSD/native/xauusd_m1.parquet"
    t0 = time.time()
    tbl = pq.read_table(p)
    print(f"Read 1.5M M1 rows in {time.time()-t0:.2f}s. Table memory: {tbl.nbytes / (1024*1024):.1f} MB")

if __name__ == "__main__":
    test()
