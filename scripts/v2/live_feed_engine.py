"""
FLUX V2 — Live Market Data Ingestion & Storage Engine
=====================================================
Dedicated continuous live ingestion architecture supporting:
1. Deriv MT5 terminal live tick and quote access (Authoritative execution feed).
2. Deriv WebSocket live tick stream (Independent verification feed).
3. Dual timestamping: source broker timestamp vs local receive timestamp.
4. Latency monitoring, out-of-order tick rejection, and stale-feed detection.
5. Storage protection: Daily partitioned rotation with storage size quotas.
6. Predictive safety lockout: Marks predictions UNAVAILABLE on stale feeds.
"""

import os
import time
import json
import math
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import List, Dict, Optional, Tuple, Any
from enum import Enum


class FeedHealthStatus(Enum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    STALE = "STALE"
    DISCONNECTED = "DISCONNECTED"


@dataclass
class LiveTick:
    """Standardized live tick observation."""
    symbol: str
    bid: float
    ask: float
    mid: float
    spread_pips: float
    source_timestamp: float   # Broker epoch seconds
    receive_timestamp: float  # Local system epoch seconds
    latency_ms: float         # Network transit delay
    tick_sequence: int
    feed_source: str          # "MT5_TERMINAL" or "DERIV_WEBSOCKET"


@dataclass
class FeedMetrics:
    """Real-time health telemetry for the live feed."""
    status: FeedHealthStatus
    last_tick_time: float
    ticks_per_second: float
    mean_spread_pips: float
    mean_latency_ms: float
    consecutive_stale_seconds: float
    predictions_eligible: bool
    status_reason: str


class LiveDataIngestionEngine:
    """
    Manages continuous live tick ingestion, validation, and storage buffer.
    """

    def __init__(
        self,
        symbol: str,
        pip_size: float = 0.0001,
        max_staleness_seconds: float = 5.0,
        max_buffer_ticks: int = 10000,
        storage_quota_mb: float = 500.0,
        base_storage_dir: str = "data/v2/live"
    ):
        self.symbol = symbol
        self.pip_size = pip_size
        self.max_staleness_seconds = max_staleness_seconds
        self.max_buffer_ticks = max_buffer_ticks
        self.storage_quota_mb = storage_quota_mb
        self.base_storage_dir = base_storage_dir

        self.tick_buffer: List[LiveTick] = []
        self.tick_sequence_counter = 0
        self.last_source_ts = -1.0
        self.last_receive_ts = -1.0

        os.makedirs(f"{self.base_storage_dir}/ticks/{self.symbol}", exist_ok=True)

    def process_incoming_tick(
        self,
        bid: float,
        ask: float,
        source_ts: float,
        receive_ts: Optional[float] = None,
        feed_source: str = "MT5_TERMINAL"
    ) -> Tuple[Optional[LiveTick], FeedMetrics]:
        """
        Validates, timestamps, and ingests an incoming live quote.
        """
        rec_ts = receive_ts if receive_ts is not None else time.time()

        # Sanity validation: Bid must be strictly positive and Ask >= Bid
        if bid <= 0 or ask < bid or math.isnan(bid) or math.isnan(ask):
            return None, self.get_health_metrics(rec_ts, override_status=FeedHealthStatus.DEGRADED, reason="Invalid bid/ask quote geometry")

        # Out-of-order timestamp detection
        if source_ts < self.last_source_ts:
            return None, self.get_health_metrics(rec_ts, override_status=FeedHealthStatus.DEGRADED, reason="Out-of-order tick received")

        spread_pips = (ask - bid) / self.pip_size
        mid = (bid + ask) / 2.0
        latency_ms = max(0.0, (rec_ts - source_ts) * 1000.0)

        self.tick_sequence_counter += 1
        tick = LiveTick(
            symbol=self.symbol,
            bid=round(bid, 5),
            ask=round(ask, 5),
            mid=round(mid, 5),
            spread_pips=round(spread_pips, 2),
            source_timestamp=source_ts,
            receive_timestamp=rec_ts,
            latency_ms=round(latency_ms, 2),
            tick_sequence=self.tick_sequence_counter,
            feed_source=feed_source
        )

        self.tick_buffer.append(tick)
        self.last_source_ts = source_ts
        self.last_receive_ts = rec_ts

        # Maintain in-memory ring buffer bound
        if len(self.tick_buffer) > self.max_buffer_ticks:
            self.tick_buffer.pop(0)

        metrics = self.get_health_metrics(rec_ts)
        return tick, metrics

    def get_health_metrics(
        self,
        current_time: Optional[float] = None,
        override_status: Optional[FeedHealthStatus] = None,
        reason: str = "Normal operation"
    ) -> FeedMetrics:
        """
        Calculates feed health and enforces prediction eligibility gating.
        """
        now = current_time if current_time is not None else time.time()
        staleness = now - self.last_receive_ts if self.last_receive_ts > 0 else 999.0

        if override_status is not None:
            status = override_status
            status_reason = reason
        elif staleness > self.max_staleness_seconds:
            status = FeedHealthStatus.STALE
            status_reason = f"No tick received for {staleness:.1f}s (exceeds threshold {self.max_staleness_seconds}s)"
        else:
            status = FeedHealthStatus.HEALTHY
            status_reason = "Feed active and synchronized"

        # Predictions are strictly gated: only healthy feeds permit model execution
        predictions_eligible = (status == FeedHealthStatus.HEALTHY)

        # Recent buffer statistics (last 60 ticks)
        recent = self.tick_buffer[-60:] if self.tick_buffer else []
        mean_spread = (sum(t.spread_pips for t in recent) / len(recent)) if recent else 0.0
        mean_lat = (sum(t.latency_ms for t in recent) / len(recent)) if recent else 0.0
        tps = (len(recent) / (recent[-1].receive_timestamp - recent[0].receive_timestamp)) if len(recent) > 1 and (recent[-1].receive_timestamp > recent[0].receive_timestamp) else 0.0

        return FeedMetrics(
            status=status,
            last_tick_time=self.last_receive_ts,
            ticks_per_second=round(tps, 2),
            mean_spread_pips=round(mean_spread, 2),
            mean_latency_ms=round(mean_lat, 2),
            consecutive_stale_seconds=round(staleness, 2),
            predictions_eligible=predictions_eligible,
            status_reason=status_reason
        )

    def check_storage_quota(self) -> Tuple[bool, float]:
        """
        Monitors on-disk tick storage size to prevent Windows storage exhaustion.
        Returns (quota_exceeded, current_size_mb).
        """
        dir_path = f"{self.base_storage_dir}/ticks/{self.symbol}"
        total_bytes = 0
        if os.path.exists(dir_path):
            for root, _, files in os.walk(dir_path):
                for f in files:
                    fp = os.path.join(root, f)
                    total_bytes += os.path.getsize(fp)

        total_mb = total_bytes / (1024 * 1024)
        exceeded = total_mb >= self.storage_quota_mb
        return exceeded, total_mb

    def flush_daily_buffer(self, target_date_str: str) -> str:
        """
        Persists in-memory tick buffer to disk in a daily partitioned file.
        """
        dir_path = f"{self.base_storage_dir}/ticks/{self.symbol}"
        out_file = f"{dir_path}/ticks_{target_date_str}.jsonl"

        with open(out_file, "a", encoding="utf-8") as f:
            for tick in self.tick_buffer:
                f.write(json.dumps(asdict(tick)) + "\n")

        self.tick_buffer.clear()
        return out_file
