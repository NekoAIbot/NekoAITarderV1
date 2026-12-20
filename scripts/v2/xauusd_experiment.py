"""
FLUX V2.1 — XAUUSD First Experiment: Readiness Diagnostics & Controlled Execution
================================================================================
Prioritizes XAUUSD using canonical native Deriv MT5 historical datasets (`M1..D1`).

Provides two strictly separated modes:
1. READ-ONLY DIAGNOSTICS (permitted while training gate is LOCKED):
   - Exact eligible sample counts and UTC date coverage across M1..D1.
   - Style-specific dataset construction fusing CausalFeaturePipeline, MultiTimeframeEngine
     completed/conflict/missing-data state, and semantically separated targets
     (direction, barrier win, masked opportunity, exit-bounded MFE/MAE, future volatility).
   - Separate strategy signal matrix (decoupled from predictive features and style routing).
   - Multi-year / full-history walk-forward validation with horizon-derived embargo,
     frozen-selection Test evaluation, and quarantined Untouched Final Holdout metadata.
2. AUTHORIZED MODEL FITTING (strictly gated behind canonical `LOCKED`/`UNLOCKED` check):
   - Benchmarks LightGBM, XGBoost, CatBoost, RandomForest, and optional PyTorch TCN
     using `EligibilityEnforcer.assert_training_authorized()` immediately before `.fit()`.
"""

from __future__ import annotations

import ctypes
import gc
import math
import os
import shutil
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


class InsufficientResourceError(RuntimeError):
    """Raised when local RAM or disk headroom fails preflight checks before fitting."""


def check_memory_preflight(
    min_available_ram_mb: float = 256.0,
    min_free_disk_mb: float = 512.0,
    dataset_bytes: int = 0,
) -> Dict[str, Any]:
    """
    Measures real host memory and disk availability prior to training.
    Prevents OOM thrashing on constrained CPUs (e.g. 3.83 GB RAM Lenovo).
    """
    total_mb = 0.0
    avail_mb = 0.0
    load_pct = 0.0

    if os.name == "nt":
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        ms = _MEMORYSTATUSEX(dwLength=ctypes.sizeof(_MEMORYSTATUSEX))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        total_mb = ms.ullTotalPhys / (1024 ** 2)
        avail_mb = ms.ullAvailPhys / (1024 ** 2)
        load_pct = float(ms.dwMemoryLoad)
    elif os.path.exists("/proc/meminfo"):
        info: Dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    num = parts[1].strip().split()[0]
                    if num.isdigit():
                        info[parts[0]] = int(num)
        total_mb = info.get("MemTotal", 0) / 1024.0
        avail_mb = info.get("MemAvailable", info.get("MemFree", 0)) / 1024.0
        load_pct = ((total_mb - avail_mb) / total_mb * 100.0) if total_mb > 0 else 0.0

    du = shutil.disk_usage(os.getcwd())
    free_disk_mb = du.free / (1024 ** 2)
    est_need_mb = max(float(min_available_ram_mb), (max(0, int(dataset_bytes)) * 4.0) / (1024 ** 2) + 128.0)
    sufficient = (avail_mb >= est_need_mb) and (free_disk_mb >= float(min_free_disk_mb))
    return {
        "total_ram_mb": round(total_mb, 2),
        "avail_ram_mb": round(avail_mb, 2),
        "memory_load_pct": round(load_pct, 1),
        "free_disk_mb": round(free_disk_mb, 2),
        "estimated_required_ram_mb": round(est_need_mb, 2),
        "min_required_disk_mb": round(float(min_free_disk_mb), 2),
        "sufficient": bool(sufficient),
    }


def assert_training_resources_available(
    min_available_ram_mb: float = 256.0,
    min_free_disk_mb: float = 512.0,
    dataset_bytes: int = 0,
) -> Dict[str, Any]:
    """Fail-closed memory and disk preflight check; refuses fitting if headroom is inadequate."""
    stats = check_memory_preflight(
        min_available_ram_mb=min_available_ram_mb,
        min_free_disk_mb=min_free_disk_mb,
        dataset_bytes=dataset_bytes,
    )
    if not stats["sufficient"]:
        raise InsufficientResourceError(
            f"Training preflight refused: avail_ram_mb={stats['avail_ram_mb']} < "
            f"required={stats['estimated_required_ram_mb']} or "
            f"free_disk_mb={stats['free_disk_mb']} < {stats['min_required_disk_mb']}."
        )
    return stats


def release_unused_bundles(*containers: Any) -> int:
    """Explicitly clears unneeded bundle dicts/lists and reclaims memory prior to fitting."""
    for item in containers:
        if isinstance(item, dict) or isinstance(item, list):
            item.clear()
    return int(gc.collect())

from scripts.v2.eligibility_enforcer import (
    EligibilityBundle,
    EligibilityEnforcer,
    EligibilityViolationError,
    PIP_SIZES,
    TF_SECONDS,
)
from scripts.v2.feature_pipeline import CausalFeaturePipeline
from scripts.v2.label_engine import TradeDirection
from scripts.v2.multi_timeframe_engine import MultiTimeframeEngine
from scripts.v2.strategies import StrategyRegistry
from scripts.v2.strategy_tournament import (
    MultiStrategyDecisionEngine,
    SplitPlan,
    StrategyTournamentEvaluator,
    TournamentConfig,
    build_chronological_split_plan,
    fit_predictive_model_authorized,
)
from scripts.v2.trading_styles import (
    EXPLICIT_STYLES,
    StyleHorizonProfile,
    StyleTargetBuilder,
    TradingStyle,
    get_default_xauusd_style_profiles,
    summarize_empirical_style_readiness,
)


ALL_XAUUSD_TIMEFRAMES: Tuple[str, ...] = ("M1", "M5", "M15", "M30", "H1", "H4", "D1")
DEFAULT_EXTENDED_SPAN_BARS: Dict[str, Optional[int]] = {
    "M5": 50000,    # ~8 months of M5 bars (~20x larger than 2,500 tail, keeping runtime fast)
    "M15": 50000,   # ~2 years of M15 bars
    "H1": None,     # Full 2011–2026 native H1 (~93,139 eligible bars)
    "H4": None,     # Full 2011–2026 native H4 (~25,162 eligible bars)
    "D1": None,     # Full 2011–2026 native D1 (~4,899 eligible bars)
}


def inspect_xauusd_native_coverage(
    enforcer: Optional[EligibilityEnforcer] = None,
    timeframes: Sequence[str] = ALL_XAUUSD_TIMEFRAMES,
    verify_checksum: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """
    Loads native XAUUSD tracks via EligibilityEnforcer (read-only) and reports exact
    eligible counts, raw counts, discontinuity counts, incomplete trims, and UTC bounds.
    """
    enf = enforcer or EligibilityEnforcer(require_unlocked_gate=False, verify_manifests_on_init=True)
    report: Dict[str, Dict[str, Any]] = {}
    for tf in timeframes:
        tf_u = tf.upper()
        mode = "daily" if tf_u == "D1" else "dense_intraday"
        bundle = enf.load_eligible_series(
            symbol="XAUUSD",
            timeframe=tf_u,
            mode=mode,
            track="native",
            verify_checksum=verify_checksum,
        )
        prov = bundle.provenance
        elig_idx = np.where(bundle.is_eligible)[0]
        elig_first = (
            datetime.fromtimestamp(int(bundle.timestamps_utc[elig_idx[0]]), tz=timezone.utc).isoformat()
            if len(elig_idx) > 0
            else None
        )
        elig_last = (
            datetime.fromtimestamp(int(bundle.timestamps_utc[elig_idx[-1]]), tz=timezone.utc).isoformat()
            if len(elig_idx) > 0
            else None
        )
        report[tf_u] = {
            "track": prov.track,
            "sha256": prov.sha256,
            "pip_size": prov.pip_size,
            "total_raw_rows": prov.total_raw_rows,
            "eligible_rows": prov.eligible_rows,
            "sparse_rows": prov.sparse_rows,
            "discontinuity_count": prov.discontinuity_count,
            "incomplete_trimmed_rows": prov.incomplete_trimmed_rows,
            "raw_min_utc": prov.min_utc.isoformat(),
            "raw_max_utc": prov.max_utc.isoformat(),
            "eligible_min_utc": elig_first,
            "eligible_max_utc": elig_last,
        }
    return report


def _compute_causal_mtf_matrix(
    eval_close_timestamps_utc: np.ndarray,
    aligned_mtf_bundles: Optional[Dict[str, EligibilityBundle]],
    context_timeframes: Sequence[str],
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes strictly causal point-in-time MTF features across ascending `eval_close_timestamps_utc`
    using completed higher/lower-TF candles (`start_ts + tf_sec <= eval_ts`), preserving
    explicit MTF conflict flags and missing-data indicators.
    """
    n = len(eval_close_timestamps_utc)
    tracked_tfs = ("M5", "M15", "M30", "H1", "H4", "D1")
    feat_names: List[str] = [
        "mtf_alignment_score",
        "mtf_is_aligned",
        "mtf_has_conflict",
        "mtf_missing_tf_count",
        "mtf_any_context_missing",
    ]
    for tf in tracked_tfs:
        pfx = tf.lower()
        feat_names.extend([f"{pfx}_available", f"{pfx}_trend_bias", f"{pfx}_momentum_score"])

    mat = np.zeros((n, len(feat_names)), dtype=np.float64)
    conflict_arr = np.zeros(n, dtype=bool)
    missing_arr = np.zeros(n, dtype=bool)

    if not aligned_mtf_bundles:
        # Explicitly flag missing MTF context rather than pretending mtf_has_conflict=False
        mat[:, 3] = float(len(context_timeframes))
        mat[:, 4] = 1.0
        missing_arr[:] = True
        return feat_names, mat, conflict_arr, missing_arr

    # Pre-index eligible completed candles per TF in O(M)
    tf_series: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for tf in tracked_tfs:
        b = aligned_mtf_bundles.get(tf)
        if b is None:
            tf_series[tf] = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64))
            continue
        mask = np.asarray(b.is_eligible, dtype=bool) & (~np.asarray(b.is_incomplete_bucket, dtype=bool))
        avail_ts = np.asarray(b.timestamps_utc[mask], dtype=np.int64) + TF_SECONDS[tf]
        opens = np.asarray(b.opens[mask], dtype=np.float64)
        closes = np.asarray(b.closes[mask], dtype=np.float64)
        tf_series[tf] = (avail_ts, opens, closes)

    cursors = {tf: 0 for tf in tracked_tfs}
    core_htf = ("M15", "H1", "H4", "D1")

    for i in range(n):
        ev_ts = int(eval_close_timestamps_utc[i])
        tf_biases: Dict[str, int] = {}
        tf_moms: Dict[str, float] = {}
        tf_avail: Dict[str, bool] = {}

        for tf in tracked_tfs:
            avail_ts, opens, closes = tf_series[tf]
            cur = cursors[tf]
            m = len(avail_ts)
            while cur < m and int(avail_ts[cur]) <= ev_ts:
                cur += 1
            cursors[tf] = cur

            if cur == 0:
                tf_avail[tf] = False
                tf_biases[tf] = 0
                tf_moms[tf] = 0.0
                continue

            tf_avail[tf] = True
            last_c = float(closes[cur - 1])
            last_o = float(opens[cur - 1])
            if cur >= 20:
                sma20 = float(np.mean(closes[cur - 20 : cur]))
                bias = 1 if last_c > sma20 else -1
            elif cur >= 5:
                sma5 = float(np.mean(closes[cur - 5 : cur]))
                bias = 1 if last_c > sma5 else -1
            else:
                bias = 1 if last_c >= last_o else -1

            if cur >= 5:
                c_m5 = float(closes[cur - 5])
                ret5 = (last_c - c_m5) / (c_m5 + 1e-9)
                mom = math.tanh(ret5 * 200.0)
            else:
                ret1 = (last_c - last_o) / (last_o + 1e-9)
                mom = math.tanh(ret1 * 200.0)

            tf_biases[tf] = bias
            tf_moms[tf] = mom

        align_score = sum(tf_biases[tf] for tf in tracked_tfs) / float(len(tracked_tfs))
        active_htf = [tf_biases[tf] for tf in core_htf if tf_avail[tf]]
        is_aligned = len(active_htf) > 0 and len(set(active_htf)) == 1

        ltf_bias = tf_biases["M5"]
        macro_bias = tf_biases["H4"]
        if ltf_bias != 0 and macro_bias != 0 and ltf_bias != macro_bias:
            has_conf = True
        elif tf_avail["H1"] and tf_avail["H4"] and tf_biases["H1"] != tf_biases["H4"]:
            has_conf = True
        elif abs(align_score) < 0.25:
            has_conf = True
        else:
            has_conf = False

        ctx_missing = sum(
            1 for ctx_tf in context_timeframes if ctx_tf != "M1" and not tf_avail.get(ctx_tf, False)
        )
        any_missing = ctx_missing > 0
        conflict_arr[i] = has_conf
        missing_arr[i] = any_missing

        row = [
            align_score,
            1.0 if is_aligned else 0.0,
            1.0 if has_conf else 0.0,
            float(ctx_missing),
            1.0 if any_missing else 0.0,
        ]
        for tf in tracked_tfs:
            row.extend([1.0 if tf_avail[tf] else 0.0, float(tf_biases[tf]), float(tf_moms[tf])])
        mat[i, :] = row

    return feat_names, mat, conflict_arr, missing_arr


def _slice_bundle_tail(bundle: EligibilityBundle, max_bars: int) -> EligibilityBundle:
    if len(bundle) <= max_bars:
        return bundle
    sl = slice(len(bundle) - max_bars, len(bundle))
    td = bundle.is_discontinuity[sl].copy()
    if len(td) > 0:
        td[0] = False
    return EligibilityBundle(
        timestamps_utc=bundle.timestamps_utc[sl],
        opens=bundle.opens[sl],
        highs=bundle.highs[sl],
        lows=bundle.lows[sl],
        closes=bundle.closes[sl],
        volumes=bundle.volumes[sl],
        spreads=bundle.spreads[sl],
        is_eligible=bundle.is_eligible[sl],
        is_sparse_regime=bundle.is_sparse_regime[sl],
        is_discontinuity=td,
        is_incomplete_bucket=bundle.is_incomplete_bucket[sl],
        provenance=bundle.provenance,
    )


REGIME_LABEL_MAP: Dict[str, int] = {
    "RANGE_COMPRESSION": 0,
    "BALANCED": 1,
    "TRENDING_EXPANSION": 2,
    "TRANSITIONAL_REVERSAL": 3,
}
DIRECTION_3CLASS_LABELS: Tuple[int, int, int] = (-1, 0, 1)  # BEARISH, NEUTRAL, BULLISH


def _build_multitask_market_arrays(
    bundle: EligibilityBundle,
    profile: StyleHorizonProfile,
    recs: Sequence[Any],
    neutral_atr_fraction: float = 0.25,
    vol_expansion_threshold: float = 1.25,
) -> Dict[str, Any]:
    """
    Derives direction-invariant multi-task targets directly from causal bar state and
    fixed schedule horizons without modifying `ModeTargetRecord` or target semantics:
      - `y_direction_3class`: -1 BEARISH / 0 NEUTRAL / +1 BULLISH using symmetric +/- ATR band
      - `y_direction_3class_idx`: 0 / 1 / 2 mapped indices for multiclass trainers
      - `y_expected_move_pips`: signed fixed-horizon market displacement (pips, pre-cost)
      - `y_regime_id`: 0..3 integer causal market regime (-1 masked for UNKNOWN)
      - `y_vol_expansion_ratio`: forward range / (causal_atr * sqrt(target_hold_bars))
      - `y_vol_expansion_label`: binary volatility expansion indicator (ratio >= threshold)
    """
    n = len(recs)
    closes = bundle.closes
    opens = bundle.opens
    pip_size = float(bundle.provenance.pip_size)
    horizon_bars = max(1, int(profile.target_hold_bars))
    tp_mult = max(float(profile.tp_atr_mult), 1e-6)

    y_dir3 = np.zeros(n, dtype=np.int64)
    y_dir3_idx = np.ones(n, dtype=np.int64)
    y_exp_move = np.zeros(n, dtype=np.float64)
    y_regime_id = np.full(n, -1, dtype=np.int64)
    y_vol_ratio = np.zeros(n, dtype=np.float64)
    y_vol_exp = np.zeros(n, dtype=np.int64)

    sqrt_h = math.sqrt(horizon_bars)
    for k, rec in enumerate(recs):
        atr_pips = float(rec.expected_move_atr_pips) / tp_mult
        band_pips = max(atr_pips * neutral_atr_fraction, 1e-6)
        h_end = min(len(closes) - 1, int(rec.signal_bar) + horizon_bars)
        move_pips = (float(closes[h_end]) - float(opens[int(rec.entry_bar)])) / pip_size
        y_exp_move[k] = move_pips

        if move_pips >= band_pips:
            d3 = 1
        elif move_pips <= -band_pips:
            d3 = -1
        else:
            d3 = 0
        y_dir3[k] = d3
        y_dir3_idx[k] = d3 + 1

        y_regime_id[k] = REGIME_LABEL_MAP.get(rec.causal_regime, -1)
        expected_range_pips = max(atr_pips * sqrt_h, 1e-6)
        ratio = float(rec.future_volatility_pips) / expected_range_pips
        y_vol_ratio[k] = ratio
        y_vol_exp[k] = int(ratio >= vol_expansion_threshold)

    return {
        "y_direction_3class": y_dir3,
        "y_direction_3class_idx": y_dir3_idx,
        "y_expected_move_pips": y_exp_move,
        "y_regime_id": y_regime_id,
        "y_vol_expansion_ratio": y_vol_ratio,
        "y_vol_expansion_label": y_vol_exp,
    }


def prepare_xauusd_style_dataset(
    bundle: EligibilityBundle,
    profile: StyleHorizonProfile,
    direction: TradeDirection = TradeDirection.LONG,
    warmup_bars: int = 200,
    max_recent_bars: Optional[int] = None,
    n_wf_splits: int = 4,
    aligned_mtf_bundles: Optional[Dict[str, EligibilityBundle]] = None,
    m1_bundle: Optional[EligibilityBundle] = None,
    embargo_seconds: Optional[int] = None,
    feature_dtype: Any = np.float64,
) -> Dict[str, Any]:
    """
    Builds causal single-TF + MultiTimeframeEngine features, semantically separated
    multi-task targets (3-class bidirectional direction, causal regime, volatility expansion,
    barrier win, masked opportunity target, exit-bounded MFE/MAE, future volatility,
    expected move, cost eligibility), decoupled strategy signal matrix, and purged
    chronological Train/Val/Test/Untouched-Holdout splits.
    Allowed in read-only RESEARCH mode while the training gate is LOCKED.
    """
    sym = bundle.provenance.symbol.upper()
    strict_pip = PIP_SIZES.get(sym, bundle.provenance.pip_size)
    EligibilityEnforcer.validate_provenance(bundle.provenance, strict_pip_size=strict_pip)
    feat_pipe = CausalFeaturePipeline()
    base_names, base_matrix, feat_valid_idx = feat_pipe.compute_features_from_bundle(
        bundle, warmup_bars=warmup_bars
    )
    feat_by_bar = {bar_idx: row_idx for row_idx, bar_idx in enumerate(feat_valid_idx)}

    tb = StyleTargetBuilder(profile, pip_size=bundle.provenance.pip_size)
    targets = tb.build_targets_from_bundle(bundle, direction=direction)

    aligned_rows: List[Tuple[List[float], Any]] = []
    for rec in targets:
        r_idx = feat_by_bar.get(rec.signal_bar)
        if r_idx is None:
            continue
        aligned_rows.append((base_matrix[r_idx], rec))
    del base_matrix, feat_by_bar, feat_valid_idx, targets

    if max_recent_bars is not None and len(aligned_rows) > max_recent_bars:
        aligned_rows = aligned_rows[-max_recent_bars:]

    if not aligned_rows:
        raise EligibilityViolationError(
            f"Zero aligned feature/target samples for {sym} {profile.style.value} ({profile.primary_timeframe})."
        )

    X_base = np.asarray([r[0] for r in aligned_rows], dtype=feature_dtype)
    recs = [r[1] for r in aligned_rows]
    del aligned_rows
    if not np.all(np.isfinite(X_base)):
        raise EligibilityViolationError("Non-finite values detected in causal base feature matrix.")

    sig_ts = np.asarray([r.signal_timestamp_utc for r in recs], dtype=np.int64)
    exit_ts = np.asarray([r.exit_timestamp_utc for r in recs], dtype=np.int64)
    tf_sec = TF_SECONDS[profile.primary_timeframe]
    eval_close_ts = sig_ts + tf_sec

    # Fuse strictly causal MultiTimeframeEngine features & conflict/missing-data state
    mtf_names, X_mtf, mtf_conflict_arr, mtf_missing_arr = _compute_causal_mtf_matrix(
        eval_close_ts,
        aligned_mtf_bundles=aligned_mtf_bundles,
        context_timeframes=profile.context_timeframes,
    )
    if feature_dtype != np.float64:
        X_mtf = X_mtf.astype(feature_dtype, copy=False)
    X = np.hstack([X_base, X_mtf]).astype(feature_dtype, copy=False)
    del X_base, X_mtf
    feat_names = list(base_names) + mtf_names
    if not np.all(np.isfinite(X)):
        raise EligibilityViolationError(f"Non-finite values detected in fused MTF {sym} feature matrix.")

    # Compute independent strategy signals on the same bars (kept separate from predictive features X)
    reg = StrategyRegistry()
    m1_src = m1_bundle if m1_bundle is not None else (aligned_mtf_bundles.get("M1") if aligned_mtf_bundles else None)
    all_sigs = reg.evaluate_all_bars(
        bundle,
        style=profile.style,
        include_short_horizon=(profile.requires_short_horizon_5m_10m and m1_src is not None),
        m1_bundle=m1_src,
    )
    strat_ids = sorted(all_sigs.keys())
    sig_bars = np.asarray([r.signal_bar for r in recs], dtype=np.int64)
    strat_mat = np.zeros((len(recs), len(strat_ids) * 2), dtype=np.float64)
    strat_col_names: List[str] = []
    for s_id in strat_ids:
        strat_col_names.extend([f"strat_{s_id}_dir", f"strat_{s_id}_conf"])
    for row_k, bar_idx in enumerate(sig_bars):
        vals: List[float] = []
        for s_id in strat_ids:
            sig = all_sigs[s_id][int(bar_idx)]
            vals.extend([float(sig.direction), float(sig.raw_confidence)])
        strat_mat[row_k, :] = vals

    # Semantically separated targets (B1) + multi-task market intelligence targets
    y_dir = np.asarray([r.direction_target for r in recs], dtype=np.int64)
    y_barrier_win = np.asarray([r.barrier_win_target for r in recs], dtype=np.int64)
    y_opp = np.asarray(
        [r.opportunity_target if r.opportunity_target is not None else -1 for r in recs],
        dtype=np.int64,
    )
    cost_mask = np.asarray([r.passes_cost_hurdle for r in recs], dtype=bool)
    opp_states = [r.opportunity_state.value for r in recs]

    y_net_pips = np.asarray([r.net_pnl_pips for r in recs], dtype=np.float64)
    y_mfe = np.asarray([r.mfe_pips for r in recs], dtype=np.float64)
    y_mae = np.asarray([r.mae_pips for r in recs], dtype=np.float64)
    y_fut_vol = np.asarray([r.future_volatility_pips for r in recs], dtype=np.float64)
    y_hold = np.asarray([r.hold_duration_bars for r in recs], dtype=np.int64)
    regimes = [r.causal_regime for r in recs]

    mt_arrays = _build_multitask_market_arrays(bundle, profile, recs)
    y_dir3 = mt_arrays["y_direction_3class"]
    y_reg_id = mt_arrays["y_regime_id"]

    resolved_embargo = tf_sec * max(1, profile.target_hold_bars) if embargo_seconds is None else int(embargo_seconds)
    # Shared market labels use the scheduled horizon even when either side exits early.
    horizon_bars = max(1, int(profile.target_hold_bars))
    label_available_ts = bundle.timestamps_utc[sig_bars + horizon_bars] + tf_sec
    split_plan: SplitPlan = build_chronological_split_plan(
        sig_ts,
        label_available_ts,
        n_wf_splits=n_wf_splits,
        embargo_seconds=resolved_embargo,
    )

    dir3_counts = {lbl: int(np.sum(y_dir3 == lbl)) for lbl in DIRECTION_3CLASS_LABELS}
    reg_counts = {name: int(np.sum(y_reg_id == idx)) for name, idx in REGIME_LABEL_MAP.items()}
    reg_counts["UNKNOWN_MASKED"] = int(np.sum(y_reg_id == -1))

    return {
        "symbol": sym,
        "style": profile.style.value,
        "timeframe": profile.primary_timeframe,
        "direction": direction.name,
        "provenance": bundle.provenance,
        "feature_names": feat_names,
        "X": X,
        "strategy_signal_names": strat_col_names,
        "strategy_signals": strat_mat,
        "mtf_has_conflict": mtf_conflict_arr,
        "mtf_missing_mask": mtf_missing_arr,
        "y_direction": y_dir,
        "y_direction_3class": y_dir3,
        "y_direction_3class_idx": mt_arrays["y_direction_3class_idx"],
        "y_expected_move_pips": mt_arrays["y_expected_move_pips"],
        "y_regime_id": y_reg_id,
        "y_vol_expansion_ratio": mt_arrays["y_vol_expansion_ratio"],
        "y_vol_expansion_label": mt_arrays["y_vol_expansion_label"],
        "y_barrier_win": y_barrier_win,
        "y_opportunity": y_opp,                # 1/0 when eligible, -1 when SUB_COST_UNECONOMIC
        "cost_eligibility_mask": cost_mask,
        "opportunity_states": opp_states,
        "y_net_pnl_pips": y_net_pips,
        "y_mfe_pips": y_mfe,
        "y_mae_pips": y_mae,
        "y_future_vol_pips": y_fut_vol,
        "y_hold_bars": y_hold,
        "signal_timestamps_utc": sig_ts,
        "exit_timestamps_utc": exit_ts,
        "label_available_timestamps_utc": label_available_ts,
        "regimes": regimes,
        "split_plan": split_plan,
        "signal_bars": sig_bars,
        "task_targets_summary": {
            "total_samples": int(len(recs)),
            "direction_3class_counts": {"BEARISH": dir3_counts[-1], "NEUTRAL": dir3_counts[0], "BULLISH": dir3_counts[1]},
            "regime_counts": reg_counts,
            "vol_expansion_rate": round(float(np.mean(mt_arrays["y_vol_expansion_label"])), 4),
            "barrier_win_rate": round(float(np.mean(y_barrier_win)), 4),
            "cost_eligible_count": int(np.sum(cost_mask)),
            "opportunity_valid_win_rate": (
                round(float(np.mean(y_opp[y_opp >= 0])), 4) if np.any(y_opp >= 0) else None
            ),
        },
    }


def prepare_bilateral_style_datasets(
    bundle: EligibilityBundle,
    profile: StyleHorizonProfile,
    warmup_bars: int = 200,
    max_recent_bars: Optional[int] = None,
    n_wf_splits: int = 4,
    aligned_mtf_bundles: Optional[Dict[str, EligibilityBundle]] = None,
    m1_bundle: Optional[EligibilityBundle] = None,
    embargo_seconds: Optional[int] = None,
    feature_dtype: Any = np.float64,
) -> Dict[str, Any]:
    """
    Constructs aligned bidirectional (`LONG` + `SHORT`) plus shared market-intelligence
    (`y_direction_3class`, `y_regime_id`, `y_vol_expansion_label`, `y_expected_move_pips`)
    targets on identical signal bars without rerunning causal MTF feature extraction twice.
    Allowed in read-only RESEARCH mode while the training gate is LOCKED.
    """
    ds_long = prepare_xauusd_style_dataset(
        bundle,
        profile,
        direction=TradeDirection.LONG,
        warmup_bars=warmup_bars,
        max_recent_bars=max_recent_bars,
        n_wf_splits=n_wf_splits,
        aligned_mtf_bundles=aligned_mtf_bundles,
        m1_bundle=m1_bundle,
        embargo_seconds=embargo_seconds,
        feature_dtype=feature_dtype,
    )
    tb = StyleTargetBuilder(profile, pip_size=bundle.provenance.pip_size)
    short_by_bar = {
        rec.signal_bar: rec for rec in tb.build_targets_from_bundle(bundle, direction=TradeDirection.SHORT)
    }

    sig_bars = ds_long["signal_bars"]
    n = len(sig_bars)
    short_valid_mask = np.zeros(n, dtype=bool)
    short_barrier_win = np.full(n, -1, dtype=np.int64)
    short_opp = np.full(n, -1, dtype=np.int64)
    short_cost_mask = np.zeros(n, dtype=bool)
    short_net_pips = np.zeros(n, dtype=np.float64)
    short_mfe = np.zeros(n, dtype=np.float64)
    short_mae = np.zeros(n, dtype=np.float64)
    short_hold = np.zeros(n, dtype=np.int64)

    for k, bar_idx in enumerate(sig_bars):
        rec = short_by_bar.get(int(bar_idx))
        if rec is None:
            continue
        short_valid_mask[k] = True
        short_barrier_win[k] = rec.barrier_win_target
        short_opp[k] = rec.opportunity_target if rec.opportunity_target is not None else -1
        short_cost_mask[k] = rec.passes_cost_hurdle
        short_net_pips[k] = rec.net_pnl_pips
        short_mfe[k] = rec.mfe_pips
        short_mae[k] = rec.mae_pips
        short_hold[k] = rec.hold_duration_bars

    valid_s_opp = short_opp[short_opp >= 0]
    valid_s_bar = short_barrier_win[short_valid_mask]
    return {
        "symbol": ds_long["symbol"],
        "style": ds_long["style"],
        "timeframe": ds_long["timeframe"],
        "long": ds_long,
        "short_targets": {
            "short_valid_mask": short_valid_mask,
            "y_barrier_win": short_barrier_win,       # 1/0 on valid bars, -1 if unavailable
            "y_opportunity": short_opp,               # 1/0 when eligible, -1 otherwise
            "cost_eligibility_mask": short_cost_mask,
            "y_net_pnl_pips": short_net_pips,
            "y_mfe_pips": short_mfe,
            "y_mae_pips": short_mae,
            "y_hold_bars": short_hold,
        },
        "bilateral_summary": {
            "total_bars": int(n),
            "direction_3class_counts": ds_long["task_targets_summary"]["direction_3class_counts"],
            "regime_counts": ds_long["task_targets_summary"]["regime_counts"],
            "vol_expansion_rate": ds_long["task_targets_summary"]["vol_expansion_rate"],
            "long_barrier_win_rate": ds_long["task_targets_summary"]["barrier_win_rate"],
            "short_barrier_win_rate": round(float(np.mean(valid_s_bar)), 4) if len(valid_s_bar) else None,
            "long_opp_valid_count": int(np.sum(ds_long["y_opportunity"] >= 0)),
            "short_opp_valid_count": int(len(valid_s_opp)),
        },
    }


def prepare_short_benchmark_dataset(bilateral_ds: Dict[str, Any]) -> Dict[str, Any]:
    """
    Constructs a SHORT-side dataset view sharing X, split_plan, and market-state targets
    without copying large matrices, preserving -1 masks for unavailable/uneconomic SHORT rows.
    """
    ds_long = bilateral_ds["long"]
    st = bilateral_ds["short_targets"]
    view = dict(ds_long)
    view["direction"] = "SHORT"
    view["y_barrier_win"] = st["y_barrier_win"]
    view["y_opportunity"] = st["y_opportunity"]
    view["cost_eligibility_mask"] = st["cost_eligibility_mask"]
    view["y_net_pnl_pips"] = st["y_net_pnl_pips"]
    # The benchmark excludes non-finite regression labels. Zero is a valid outcome.
    for key in ("y_mfe_pips", "y_mae_pips", "y_hold_bars"):
        view[key] = np.where(st["short_valid_mask"], st[key], np.nan)
    return view


def _extract_latest_mtf_conflict(
    aligned_bundles: Dict[str, EligibilityBundle],
    eval_dt: datetime,
    pip_size: float = 0.01,
) -> Tuple[bool, Dict[str, Any]]:
    """Evaluates causal point-in-time MTF conflict via MultiTimeframeEngine."""
    mtf_engine = MultiTimeframeEngine(pip_size=pip_size)
    # Trim higher-TF bundles slightly on tail for responsive snapshot without missing context
    trimmed = {
        tf: _slice_bundle_tail(b, 500 if tf != "M1" else 2000)
        for tf, b in aligned_bundles.items()
    }
    snap = mtf_engine.extract_from_aligned_bundles(trimmed, eval_dt)
    missing_tfs = [tf.value for tf, st in snap.states.items() if st.last_completed_candle is None]
    return bool(snap.has_conflict), {
        "alignment_score": round(snap.alignment_score, 4),
        "is_aligned": snap.is_aligned,
        "has_conflict": snap.has_conflict,
        "conflict_type": snap.conflict_type,
        "dominant_regime": snap.dominant_regime,
        "missing_timeframes": missing_tfs,
    }


def run_xauusd_readiness_diagnostics(
    enforcer: Optional[EligibilityEnforcer] = None,
    span_bars_by_tf: Optional[Dict[str, Optional[int]]] = None,
    include_recent_2500_comparison: bool = True,
    verify_checksum: bool = True,
) -> Dict[str, Any]:
    """
    Executes read-only XAUUSD First Experiment Readiness & Multi-Year Historical Audit across:
    1. Canonical gate verification (`LOCKED`).
    2. Exact coverage across native M1..D1 tracks.
    3. Real MTF conflict & missing-data state via MultiTimeframeEngine (zero hardcoding).
    4. Mode-specific target readiness (SCALPING, INTRADAY, SHORT_HOLD, LONG_HOLD).
    5. Meaningful historical spans (full H1/H4 + multi-year M5/M15) AND 2,500-bar tail comparison,
       using horizon-derived embargo and reporting Train/Val WF vs Test vs Untouched Holdout separately.
    """
    gate_status, spec_path = EligibilityEnforcer.check_spec_gate_status()
    enf = enforcer or EligibilityEnforcer(require_unlocked_gate=False, verify_manifests_on_init=True)
    profiles = get_default_xauusd_style_profiles()
    coverage = inspect_xauusd_native_coverage(enf, timeframes=ALL_XAUUSD_TIMEFRAMES, verify_checksum=verify_checksum)

    needed_tfs = ("M1", "M5", "M15", "M30", "H1", "H4", "D1")
    native_bundles: Dict[str, EligibilityBundle] = {}
    for tf in needed_tfs:
        mode = "daily" if tf == "D1" else "dense_intraday"
        native_bundles[tf] = enf.load_eligible_series(
            symbol="XAUUSD",
            timeframe=tf,
            mode=mode,
            track="native",
            verify_checksum=verify_checksum,
        )

    m1_bundle = native_bundles["M1"]
    spans = span_bars_by_tf if span_bars_by_tf is not None else DEFAULT_EXTENDED_SPAN_BARS
    tournament_eval = StrategyTournamentEvaluator(
        registry=StrategyRegistry(),
        config=TournamentConfig(min_oos_trades=15, min_positive_fold_ratio=0.5),
    )
    decision_engine = MultiStrategyDecisionEngine()

    style_readiness: Dict[str, Any] = {}
    auto_inputs: Dict[TradingStyle, Tuple[Any, List[Any]]] = {}
    cost_ratios: Dict[TradingStyle, float] = {}

    for style in EXPLICIT_STYLES:
        prof = profiles[style]
        full_b = native_bundles[prof.primary_timeframe]
        max_n = spans.get(prof.primary_timeframe)
        eval_bundle = _slice_bundle_tail(full_b, max_n) if max_n is not None else full_b

        m1_slice = None
        if prof.requires_short_horizon_5m_10m:
            # Slice matching time span + 600s lead-in of M1 bars
            min_m1_ts = int(eval_bundle.timestamps_utc[0]) - 600
            idx0 = int(np.searchsorted(m1_bundle.timestamps_utc, min_m1_ts, side="left"))
            if idx0 < len(m1_bundle):
                m1_slice = _slice_bundle_tail(m1_bundle, len(m1_bundle) - idx0)

        embargo_sec = TF_SECONDS[prof.primary_timeframe] * max(1, prof.target_hold_bars)
        long_summary = summarize_empirical_style_readiness(eval_bundle, prof, direction=TradeDirection.LONG)
        short_summary = summarize_empirical_style_readiness(eval_bundle, prof, direction=TradeDirection.SHORT)
        ds_long = prepare_xauusd_style_dataset(
            eval_bundle,
            prof,
            direction=TradeDirection.LONG,
            aligned_mtf_bundles=native_bundles,
            m1_bundle=m1_slice,
            embargo_seconds=embargo_sec,
        )
        sp: SplitPlan = ds_long["split_plan"]
        tour = tournament_eval.evaluate_style_tournament(
            eval_bundle,
            prof,
            n_wf_splits=4,
            embargo_seconds=embargo_sec,
            m1_bundle=m1_slice,
        )

        tail_2500_summary = None
        if include_recent_2500_comparison and len(eval_bundle) > 2500:
            tail_b = _slice_bundle_tail(full_b, 2500)
            tail_tour = tournament_eval.evaluate_style_tournament(
                tail_b, prof, n_wf_splits=4, embargo_seconds=embargo_sec, m1_bundle=m1_slice
            )
            tail_2500_summary = {
                "bars": len(tail_b),
                "eligible_strategies_oos": tail_tour["eligible_strategy_count"],
                "top_strategies": [
                    {
                        "strategy_id": m.strategy_id,
                        "n_trades": m.n_trades,
                        "net_expectancy_pips": m.net_expectancy_pips,
                        "profit_factor": m.profit_factor,
                        "wf_stability": m.walk_forward_stability_score,
                        "eligible": m.eligible_to_route,
                    }
                    for m in tail_tour["leaderboard"][:3]
                ],
            }

        lb = tour["leaderboard"]
        t_map = {m.strategy_id: m for m in lb}
        all_sigs = tournament_eval.registry.evaluate_all_bars(
            eval_bundle,
            style=style,
            include_short_horizon=prof.requires_short_horizon_5m_10m,
            m1_bundle=m1_slice,
        )
        last_bar = len(eval_bundle) - 1
        last_sigs = [sigs[last_bar] for sigs in all_sigs.values()]
        last_regime = ds_long["regimes"][-1] if ds_long["regimes"] else "UNKNOWN"

        eval_dt = datetime.fromtimestamp(
            int(eval_bundle.timestamps_utc[last_bar]) + TF_SECONDS[prof.primary_timeframe],
            tz=timezone.utc,
        )
        mtf_conflict, mtf_snapshot_meta = _extract_latest_mtf_conflict(
            native_bundles, eval_dt, pip_size=eval_bundle.provenance.pip_size
        )

        tb_recs = StyleTargetBuilder(prof, pip_size=eval_bundle.provenance.pip_size).build_targets_from_bundle(
            eval_bundle, direction=TradeDirection.LONG
        )
        latest_ratio = tb_recs[-1].expected_move_to_cost_ratio if tb_recs else 0.0
        cost_ratios[style] = latest_ratio

        dec = decision_engine.decide(
            selected_style=style,
            signals=last_sigs,
            tournament_metrics=t_map,
            current_regime=last_regime,
            mtf_has_conflict=mtf_conflict,
            expected_move_to_cost_ratio=latest_ratio,
            min_required_move_to_cost_ratio=prof.min_expected_move_to_cost_ratio,
        )
        auto_inputs[style] = (dec, lb)

        style_readiness[style.value] = {
            "timeframe": prof.primary_timeframe,
            "span_bars": len(eval_bundle),
            "span_start_utc": datetime.fromtimestamp(int(eval_bundle.timestamps_utc[0]), tz=timezone.utc).isoformat(),
            "span_end_utc": datetime.fromtimestamp(int(eval_bundle.timestamps_utc[-1]), tz=timezone.utc).isoformat(),
            "target_hold_bars": prof.target_hold_bars,
            "target_hold_minutes": round(prof.target_hold_minutes, 1),
            "feature_count": len(ds_long["feature_names"]),
            "strategy_signal_columns": len(ds_long["strategy_signal_names"]),
            "aligned_samples": int(len(ds_long["X"])),
            "cost_eligible_samples": int(np.sum(ds_long["cost_eligibility_mask"])),
            "splits": {
                "train_val": int(len(sp.train_val_idx)),
                "wf_folds": len(sp.walk_forward_folds),
                "test": int(len(sp.test_idx)),
                "untouched_holdout": int(len(sp.untouched_holdout_idx)),
                "embargo_seconds": sp.embargo_seconds,
                "holdout_start_utc": datetime.fromtimestamp(sp.holdout_start_utc, tz=timezone.utc).isoformat(),
                "holdout_end_utc": datetime.fromtimestamp(sp.holdout_end_utc, tz=timezone.utc).isoformat(),
            },
            "mtf_latest_state": mtf_snapshot_meta,
            "empirical_long": long_summary,
            "empirical_short": short_summary,
            "walk_forward_validation": {
                "eligible_strategies_oos": tour["eligible_strategy_count"],
                "top_strategies": [
                    {
                        "strategy_id": m.strategy_id,
                        "n_trades": m.n_trades,
                        "net_expectancy_pips": m.net_expectancy_pips,
                        "mean_total_cost_pips": round(m.gross_expectancy_pips - m.net_expectancy_pips, 2),
                        "profit_factor": m.profit_factor,
                        "max_drawdown_pips": m.max_drawdown_pips,
                        "win_rate": m.win_rate,
                        "wf_stability": m.walk_forward_stability_score,
                        "regime_breakdown": m.regime_breakdown,
                        "eligible": m.eligible_to_route,
                    }
                    for m in lb[:5]
                ],
            },
            "test_split_evaluation": tour["test_split_evaluation"],
            "untouched_holdout_metadata": tour["untouched_holdout_metadata"],
            "recent_2500_comparison": tail_2500_summary,
            "latest_decision": dec.action,
            "latest_decision_reason": dec.decision_reason,
        }

    auto_dec = decision_engine.select_auto_style(auto_inputs, cost_ratios_by_style=cost_ratios)

    return {
        "spec_gate_status": gate_status,
        "spec_path": str(spec_path),
        "native_xauusd_coverage": coverage,
        "style_readiness": style_readiness,
        "auto_mode_recommendation": {
            "action": auto_dec.action,
            "effective_style": auto_dec.effective_style.value if auto_dec.effective_style else None,
            "reason": auto_dec.decision_reason,
        },
    }


PREDICTIVE_TASK_SPECS: Dict[str, Dict[str, Any]] = {
    "direction_3class": {
        "target_key": "y_direction_3class_idx",
        "task_type": "multiclass",
        "n_classes": 3,
        "mask_value": None,
        "description": "3-class bidirectional market direction (0=BEARISH, 1=NEUTRAL, 2=BULLISH)",
    },
    "regime_state": {
        "target_key": "y_regime_id",
        "task_type": "multiclass",
        "n_classes": 4,
        "mask_value": -1,
        "description": "Causal market regime state (RANGE_COMPRESSION/BALANCED/TRENDING_EXPANSION/TRANSITIONAL_REVERSAL)",
    },
    "volatility_expansion": {
        "target_key": "y_vol_expansion_label",
        "task_type": "binary",
        "n_classes": 2,
        "mask_value": None,
        "description": "Forward volatility expansion state relative to causal trailing ATR*sqrt(horizon)",
    },
    "future_volatility_regression": {
        "target_key": "y_future_vol_pips",
        "task_type": "regression",
        "mask_value": None,
        "description": "Realized fixed-horizon high-low volatility range (pips)",
    },
    "barrier_tp_win": {
        "target_key": "y_barrier_win",
        "task_type": "binary",
        "n_classes": 2,
        "mask_value": -1,
        "description": "Pure barrier TP-before-SL outcome probability (pre-cost, direction-specific; -1 masked)",
    },
    "opportunity_cost_eligible": {
        "target_key": "y_opportunity",
        "task_type": "binary",
        "n_classes": 2,
        "mask_value": -1,
        "description": "Cost-gated trade opportunity quality (-1 masked when SUB_COST_UNECONOMIC)",
    },
    "mfe_regression": {
        "target_key": "y_mfe_pips",
        "task_type": "regression",
        "mask_value": None,
        "description": "Exit-bounded Maximum Favorable Excursion (pips)",
    },
    "mae_regression": {
        "target_key": "y_mae_pips",
        "task_type": "regression",
        "mask_value": None,
        "description": "Exit-bounded Maximum Adverse Excursion (pips)",
    },
    "expected_move_regression": {
        "target_key": "y_expected_move_pips",
        "task_type": "regression",
        "mask_value": None,
        "description": "Signed underlying fixed-horizon price displacement (pips, pre-cost)",
    },
    "hold_duration_regression": {
        "target_key": "y_hold_bars",
        "task_type": "regression",
        "mask_value": None,
        "description": "Exit holding duration (bars)",
    },
}

DEFAULT_MULTI_TASK_BENCHMARK: Tuple[str, ...] = (
    "direction_3class",
    "regime_state",
    "volatility_expansion",
    "barrier_tp_win",
    "opportunity_cost_eligible",
    "mfe_regression",
    "mae_regression",
    "expected_move_regression",
)


def _resolve_available_model_builders(
    task_type: str,
    requested_families: Optional[Sequence[str]] = None,
    local_n_jobs: int = 1,
    rf_n_estimators: int = 100,
    rf_max_depth: int = 6,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """
    Lazily resolves requested model builders (`RandomForest`, `LightGBM`, `XGBoost`, `CatBoost`)
    for classification or regression without failing globally when optional libraries are missing.
    Defaults RandomForest to `n_jobs=1` and bounded depth/trees for constrained RAM hosts.
    """
    wanted = list(requested_families) if requested_families is not None else [
        "RandomForest",
        "LightGBM",
        "XGBoost",
        "CatBoost",
    ]
    available: Dict[str, Any] = {}
    unavailable: Dict[str, str] = {}

    for fam in wanted:
        if fam == "RandomForest":
            try:
                if task_type == "regression":
                    from sklearn.ensemble import RandomForestRegressor
                    available[fam] = lambda _cls=RandomForestRegressor: _cls(
                        n_estimators=rf_n_estimators, max_depth=rf_max_depth, random_state=42, n_jobs=local_n_jobs
                    )
                else:
                    from sklearn.ensemble import RandomForestClassifier
                    available[fam] = lambda _cls=RandomForestClassifier: _cls(
                        n_estimators=rf_n_estimators,
                        max_depth=rf_max_depth,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=local_n_jobs,
                    )
            except ImportError as exc:
                unavailable[fam] = str(exc)
        elif fam == "LightGBM":
            try:
                import lightgbm as lgb
                if task_type == "regression":
                    available[fam] = lambda _mod=lgb: _mod.LGBMRegressor(
                        n_estimators=150, max_depth=5, learning_rate=0.03, random_state=42, verbose=-1
                    )
                else:
                    available[fam] = lambda _mod=lgb: _mod.LGBMClassifier(
                        n_estimators=150, max_depth=5, learning_rate=0.03, class_weight="balanced", random_state=42, verbose=-1
                    )
            except ImportError as exc:
                unavailable[fam] = str(exc)
        elif fam == "XGBoost":
            try:
                import xgboost as xgb
                if task_type == "regression":
                    available[fam] = lambda _mod=xgb: _mod.XGBRegressor(
                        n_estimators=150, max_depth=5, learning_rate=0.03, random_state=42
                    )
                else:
                    available[fam] = lambda _mod=xgb: _mod.XGBClassifier(
                        n_estimators=150, max_depth=5, learning_rate=0.03, random_state=42, eval_metric="logloss"
                    )
            except ImportError as exc:
                unavailable[fam] = str(exc)
        elif fam == "CatBoost":
            try:
                if task_type == "regression":
                    from catboost import CatBoostRegressor
                    available[fam] = lambda _cls=CatBoostRegressor: _cls(
                        iterations=150, depth=5, learning_rate=0.03, random_seed=42, verbose=0
                    )
                else:
                    from catboost import CatBoostClassifier
                    available[fam] = lambda _cls=CatBoostClassifier: _cls(
                        iterations=150, depth=5, learning_rate=0.03, auto_class_weights="Balanced", random_seed=42, verbose=0
                    )
            except ImportError as exc:
                unavailable[fam] = str(exc)
        else:
            unavailable[fam] = f"Unsupported model family '{fam}'"
    return available, unavailable


def _compute_classification_metrics(
    y_true: np.ndarray,
    preds: np.ndarray,
    probs: Optional[np.ndarray],
    classes: Sequence[int],
) -> Dict[str, Any]:
    """Computes accuracy, balanced accuracy, macro F1, ROC-AUC (binary), and Brier calibration."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(preds, dtype=np.int64)
    acc = float(np.mean(y_t == y_p)) if len(y_t) else 0.0

    recalls: List[float] = []
    f1s: List[float] = []
    for c in classes:
        tp = int(np.sum((y_t == c) & (y_p == c)))
        fp = int(np.sum((y_t != c) & (y_p == c)))
        fn = int(np.sum((y_t == c) & (y_p != c)))
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if np.any(y_t == c):
            recalls.append(rec)
            f1s.append(f1)

    balanced_acc = float(np.mean(recalls)) if recalls else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    brier: Optional[float] = None
    auc: Optional[float] = None
    if probs is not None and len(y_t) > 0:
        pr = np.asarray(probs, dtype=np.float64)
        if pr.ndim == 2 and pr.shape[1] == len(classes):
            onehot = np.zeros_like(pr)
            for idx_c, c_val in enumerate(classes):
                onehot[y_t == c_val, idx_c] = 1.0
            brier = float(np.mean(np.sum((pr - onehot) ** 2, axis=1)))
        elif pr.ndim == 1 and len(classes) == 2:
            y_bin = (y_t == classes[-1]).astype(np.float64)
            brier = float(np.mean((pr - y_bin) ** 2))
            if len(np.unique(y_bin)) == 2:
                try:
                    from sklearn.metrics import roc_auc_score
                    auc = float(roc_auc_score(y_bin, pr))
                except Exception:
                    auc = None

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "brier_score": round(brier, 4) if brier is not None else None,
        "roc_auc": round(auc, 4) if auc is not None else None,
    }


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Computes MAE, RMSE, Pearson correlation, and directional sign agreement."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) == 0:
        return {"mae": 0.0, "rmse": 0.0, "pearson_r": None, "sign_accuracy": 0.0}
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    sign_acc = float(np.mean(np.sign(yt) == np.sign(yp)))
    corr: Optional[float] = None
    if np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
        corr = float(np.corrcoef(yt, yp)[0, 1])
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "pearson_r": round(corr, 4) if corr is not None and math.isfinite(corr) else None,
        "sign_accuracy": round(sign_acc, 4),
    }


def _summarize_trade_actions(
    actions: np.ndarray,
    long_net_pnl_pips: np.ndarray,
    short_net_pnl_pips: np.ndarray,
    regimes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Summarizes post-cost bidirectional economic metrics (+1 LONG, -1 SHORT, 0 NO_TRADE)."""
    n_total = int(len(actions))
    trade_mask = actions != 0
    n_trades = int(np.sum(trade_mask))
    if n_total == 0:
        return {
            "bars_evaluated": 0,
            "n_trades": 0,
            "long_trades": 0,
            "short_trades": 0,
            "no_trade_rate": 1.0,
            "win_rate": 0.0,
            "net_expectancy_pips": 0.0,
            "total_net_pnl_pips": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_pips": 0.0,
            "regime_breakdown": {},
        }

    pnls: List[float] = []
    reg_buckets: Dict[str, List[float]] = {}
    for k in range(n_total):
        act = int(actions[k])
        if act == 0:
            continue
        p = float(long_net_pnl_pips[k]) if act > 0 else float(short_net_pnl_pips[k])
        pnls.append(p)
        if regimes is not None:
            r_lbl = str(regimes[k])
            reg_buckets.setdefault(r_lbl, []).append(p)

    arr = np.asarray(pnls, dtype=np.float64)
    gross_wins = float(np.sum(arr[arr > 0])) if len(arr) else 0.0
    gross_losses = float(np.abs(np.sum(arr[arr < 0]))) if len(arr) else 0.0
    pf = gross_wins / max(gross_losses, 1e-9) if len(arr) else 0.0
    eq = np.cumsum(arr) if len(arr) else np.zeros(0, dtype=np.float64)
    peak = np.maximum.accumulate(eq) if len(eq) else np.zeros(0, dtype=np.float64)
    mdd = float(np.max(peak - eq)) if len(eq) else 0.0

    reg_summary = {
        r_name: {
            "n_trades": len(vals),
            "net_expectancy_pips": round(float(np.mean(vals)), 3),
            "win_rate": round(float(np.mean(np.asarray(vals) > 0.0)), 4),
        }
        for r_name, vals in sorted(reg_buckets.items())
    }
    return {
        "bars_evaluated": n_total,
        "n_trades": n_trades,
        "long_trades": int(np.sum(actions > 0)),
        "short_trades": int(np.sum(actions < 0)),
        "no_trade_rate": round(1.0 - (n_trades / max(n_total, 1)), 4),
        "win_rate": round(float(np.mean(arr > 0.0)), 4) if n_trades else 0.0,
        "net_expectancy_pips": round(float(np.mean(arr)), 3) if n_trades else 0.0,
        "total_net_pnl_pips": round(float(np.sum(arr)), 2) if n_trades else 0.0,
        "profit_factor": round(min(pf, 999.0), 4) if n_trades else 0.0,
        "max_drawdown_pips": round(mdd, 2),
        "regime_breakdown": reg_summary,
    }


def evaluate_strategy_model_complementarity(
    rule_signals: Sequence[int],
    long_net_pnl_pips: Sequence[float],
    short_net_pnl_pips: Sequence[float],
    long_probs: Optional[Sequence[float]] = None,
    short_probs: Optional[Sequence[float]] = None,
    regimes: Optional[Sequence[str]] = None,
    long_outcomes: Optional[Sequence[int]] = None,
    short_outcomes: Optional[Sequence[int]] = None,
    min_prob_threshold: float = 0.55,
    prob_margin: float = 0.05,
) -> Dict[str, Any]:
    """
    Compares standalone rule-strategy economics against model-assisted confirmation filtering
    and standalone predictive thresholding on identical out-of-sample bars after full costs.
    Never calls `.fit()` and explicitly exposes when model confirmation helps vs hurts.
    """
    sig_arr = np.asarray(rule_signals, dtype=np.int64)
    l_pnl = np.asarray(long_net_pnl_pips, dtype=np.float64)
    s_pnl = np.asarray(short_net_pnl_pips, dtype=np.float64)
    if not (len(sig_arr) == len(l_pnl) == len(s_pnl)):
        raise ValueError("Signal and PnL arrays must share the same length.")

    rule_summary = _summarize_trade_actions(sig_arr, l_pnl, s_pnl, regimes=regimes)
    out: Dict[str, Any] = {
        "rule_baseline": rule_summary,
        "model_assisted_filter": None,
        "model_standalone": None,
        "calibration": None,
        "complementarity_verdict": "RULE_BASELINE_ONLY_NO_MODEL_PROBS",
    }

    if long_probs is None or short_probs is None:
        return out

    p_l = np.asarray(long_probs, dtype=np.float64)
    p_s = np.asarray(short_probs, dtype=np.float64)
    if not (len(p_l) == len(p_s) == len(sig_arr)):
        raise ValueError("Probability arrays must match signal length.")

    assisted = np.zeros_like(sig_arr)
    standalone = np.zeros_like(sig_arr)
    for k in range(len(sig_arr)):
        if (p_l[k] >= min_prob_threshold) and ((p_l[k] - p_s[k]) >= prob_margin):
            standalone[k] = 1
        elif (p_s[k] >= min_prob_threshold) and ((p_s[k] - p_l[k]) >= prob_margin):
            standalone[k] = -1

        if sig_arr[k] > 0 and p_l[k] >= min_prob_threshold and (p_l[k] - p_s[k]) >= prob_margin:
            assisted[k] = 1
        elif sig_arr[k] < 0 and p_s[k] >= min_prob_threshold and (p_s[k] - p_l[k]) >= prob_margin:
            assisted[k] = -1

    assisted_summary = _summarize_trade_actions(assisted, l_pnl, s_pnl, regimes=regimes)
    standalone_summary = _summarize_trade_actions(standalone, l_pnl, s_pnl, regimes=regimes)
    assisted_summary["filtered_out_trades"] = int(rule_summary["n_trades"] - assisted_summary["n_trades"])

    cal: Dict[str, Optional[float]] = {"long_brier": None, "short_brier": None}
    if long_outcomes is not None and len(long_outcomes) == len(p_l):
        yt_l = np.asarray(long_outcomes, dtype=np.float64)
        valid_l = yt_l >= 0
        if np.any(valid_l):
            cal["long_brier"] = round(float(np.mean((p_l[valid_l] - yt_l[valid_l]) ** 2)), 4)
    if short_outcomes is not None and len(short_outcomes) == len(p_s):
        yt_s = np.asarray(short_outcomes, dtype=np.float64)
        valid_s = yt_s >= 0
        if np.any(valid_s):
            cal["short_brier"] = round(float(np.mean((p_s[valid_s] - yt_s[valid_s]) ** 2)), 4)

    helps_exp = assisted_summary["net_expectancy_pips"] > rule_summary["net_expectancy_pips"]
    helps_pf = assisted_summary["profit_factor"] > rule_summary["profit_factor"]
    if assisted_summary["n_trades"] == 0 and rule_summary["n_trades"] > 0:
        verdict = "MODEL_OVERFILTERED_TO_NO_TRADE"
    elif helps_exp and helps_pf:
        verdict = "MODEL_FILTER_IMPROVES_RULE_ECONOMICS"
    elif (not helps_exp) and (not helps_pf):
        verdict = "MODEL_FILTER_DEGRADES_RULE_ECONOMICS"
    else:
        verdict = "MODEL_FILTER_MIXED_IMPACT"

    out["model_assisted_filter"] = assisted_summary
    out["model_standalone"] = standalone_summary
    out["calibration"] = cal
    out["model_improves_expectancy"] = helps_exp
    out["model_improves_profit_factor"] = helps_pf
    out["complementarity_verdict"] = verdict
    return out


def extract_valid_task_indices(
    y_raw: np.ndarray,
    idx: np.ndarray,
    task_spec: Dict[str, Any],
) -> np.ndarray:
    """
    Filters indices to strictly unmasked, valid samples for the requested task.
    Masked classification sentinels (`mask_value`, `< 0`) and non-finite regression values
    are unconditionally excluded so masked labels can never enter `.fit()`.
    """
    y_slice = y_raw[idx]
    mask_val = task_spec.get("mask_value")
    task_type = task_spec["task_type"]
    valid = np.ones(len(idx), dtype=bool)
    if mask_val is not None:
        valid &= (y_slice != mask_val)
    if task_type in ("binary", "multiclass"):
        valid &= (y_slice >= 0)
    else:
        valid &= np.isfinite(y_slice)
    return idx[valid]


def fit_scoped_research_model(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    provenance: Any,
    style: str,
    task_name: str,
    model_family: str,
    output_dir: str,
    charter_path: Optional[str] = None,
    spec_path: Optional[str] = None,
    verify_source_file_checksum: bool = True,
) -> Any:
    """
    Scoped XAUUSD research fitting boundary enforced by `xauusd_research_experiment_charter.json`.
    Leaves canonical global gate & production export strictly LOCKED.
    """
    EligibilityEnforcer.assert_scoped_research_experiment_authorized(
        provenance=provenance,
        style=style,
        task_name=task_name,
        model_family=model_family,
        output_dir=output_dir,
        charter_path=charter_path,
        spec_path=spec_path,
        verify_source_file_checksum=verify_source_file_checksum,
    )
    return model.fit(X_train, y_train)


def _execute_multitask_benchmark_core(
    dataset: Dict[str, Any],
    tasks: Sequence[str],
    model_families: Optional[Sequence[str]],
    fit_fn: Any,
    local_n_jobs: int = 1,
) -> Dict[str, Any]:
    """Shared walk-forward multi-task execution kernel with masked-label & sparse-class safeguards."""
    X_fit = np.asarray(dataset["X"], dtype=np.float32)
    sp: SplitPlan = dataset["split_plan"]
    task_results: Dict[str, Any] = {}
    availability_report: Dict[str, Any] = {}

    for task_name in tasks:
        spec = PREDICTIVE_TASK_SPECS.get(task_name)
        if spec is None:
            task_results[task_name] = {"status": "SKIPPED_UNKNOWN_TASK"}
            continue
        t_key = spec["target_key"]
        if t_key not in dataset:
            task_results[task_name] = {"status": f"SKIPPED_MISSING_TARGET:{t_key}"}
            continue

        y_raw = np.asarray(dataset[t_key])
        task_type = spec["task_type"]
        builders, unavailable = _resolve_available_model_builders(
            task_type=task_type,
            requested_families=model_families,
            local_n_jobs=local_n_jobs,
        )
        availability_report[task_type] = {
            "available": sorted(builders.keys()),
            "unavailable": unavailable,
        }
        if not builders:
            task_results[task_name] = {
                "status": "SKIPPED_NO_AVAILABLE_MODELS",
                "unavailable_families": unavailable,
            }
            continue

        model_folds: Dict[str, List[Dict[str, Any]]] = {name: [] for name in builders}
        for tr_idx, va_idx in sp.walk_forward_folds:
            tr_sub = extract_valid_task_indices(y_raw, tr_idx, spec)
            va_sub = extract_valid_task_indices(y_raw, va_idx, spec)
            if len(tr_sub) < 20 or len(va_sub) == 0:
                continue

            if task_type in ("binary", "multiclass"):
                y_tr_orig = np.asarray(y_raw[tr_sub], dtype=np.int64)
                y_va_orig = np.asarray(y_raw[va_sub], dtype=np.int64)
                if np.any(y_tr_orig < 0) or np.any(y_va_orig < 0):
                    raise EligibilityViolationError(f"Negative sentinel leaked into task {task_name!r}!")
                uniq_tr = sorted(int(v) for v in np.unique(y_tr_orig))
                if len(uniq_tr) < 2:
                    continue

                # Contiguous 0..K-1 fold encoding protects GBDTs/XGBoost when rare classes drop out
                y_tr_enc = np.searchsorted(uniq_tr, y_tr_orig).astype(np.int64)
                classes = list(range(int(spec["n_classes"]))) if task_type == "multiclass" else [0, 1]
                for m_name, ctor in builders.items():
                    mdl = ctor()
                    fit_fn(mdl, X_fit[tr_sub], y_tr_enc, task_name=task_name, model_family=m_name)
                    enc_preds = np.asarray(mdl.predict(X_fit[va_sub]), dtype=np.int64)
                    preds = np.asarray([uniq_tr[int(p)] if 0 <= int(p) < len(uniq_tr) else uniq_tr[0] for p in enc_preds], dtype=np.int64)
                    probs = None
                    if hasattr(mdl, "predict_proba"):
                        raw_p = np.asarray(mdl.predict_proba(X_fit[va_sub]), dtype=np.float64)
                        if raw_p.ndim == 2:
                            mdl_cls_enc = list(getattr(mdl, "classes_", range(len(uniq_tr))))
                            aligned_p = np.zeros((len(va_sub), len(classes)), dtype=np.float64)
                            for j_src, c_enc in enumerate(mdl_cls_enc):
                                orig_c = uniq_tr[int(c_enc)] if 0 <= int(c_enc) < len(uniq_tr) else None
                                if orig_c in classes:
                                    aligned_p[:, classes.index(orig_c)] = raw_p[:, j_src]
                            probs = aligned_p[:, 1] if task_type == "binary" else aligned_p
                    metrics = _compute_classification_metrics(y_va_orig, preds, probs, classes)
                    metrics["n_train"] = int(len(tr_sub))
                    metrics["n_val"] = int(len(va_sub))
                    metrics["observed_train_classes"] = uniq_tr
                    model_folds[m_name].append(metrics)
                    del mdl
            else:
                y_tr_reg = np.asarray(y_raw[tr_sub], dtype=np.float32)
                y_va_reg = np.asarray(y_raw[va_sub], dtype=np.float32)
                for m_name, ctor in builders.items():
                    mdl = ctor()
                    fit_fn(mdl, X_fit[tr_sub], y_tr_reg, task_name=task_name, model_family=m_name)
                    y_pred = mdl.predict(X_fit[va_sub])
                    metrics = _compute_regression_metrics(y_va_reg, y_pred)
                    metrics["n_train"] = int(len(tr_sub))
                    metrics["n_val"] = int(len(va_sub))
                    model_folds[m_name].append(metrics)
                    del mdl
            gc.collect()

        task_results[task_name] = {
            "task_type": task_type,
            "target_key": t_key,
            "description": spec["description"],
            "wf_folds": model_folds,
        }

    compat_acc: Dict[str, List[float]] = {}
    compat_src = task_results.get("barrier_tp_win") or task_results.get("direction_3class") or {}
    for m_name, fold_list in compat_src.get("wf_folds", {}).items():
        compat_acc[m_name] = [f["accuracy"] for f in fold_list]

    return {
        "symbol": dataset["symbol"],
        "style": dataset["style"],
        "direction": dataset.get("direction", "UNKNOWN"),
        "wf_validation_accuracy": compat_acc,
        "task_results": task_results,
        "model_availability": availability_report,
    }


def run_xauusd_authorized_model_benchmark(
    dataset: Dict[str, Any],
    spec_path: Optional[str] = None,
    tasks: Optional[Sequence[str]] = None,
    model_families: Optional[Sequence[str]] = None,
    min_available_ram_mb: float = 256.0,
) -> Dict[str, Any]:
    """
    Execution-boundary-guarded multi-task & multi-model comparison across direction,
    market-state regime/volatility, barrier probability, masked opportunity quality, and
    excursion/expected-move regressions. Refuses IMMEDIATELY while training gate is LOCKED.
    """
    EligibilityEnforcer.assert_training_authorized(spec_path=spec_path)
    x_arr = np.asarray(dataset["X"])
    assert_training_resources_available(
        min_available_ram_mb=min_available_ram_mb,
        dataset_bytes=int(x_arr.nbytes),
    )
    requested_tasks = list(tasks) if tasks is not None else list(DEFAULT_MULTI_TASK_BENCHMARK)
    return _execute_multitask_benchmark_core(
        dataset=dataset,
        tasks=requested_tasks,
        model_families=model_families,
        fit_fn=lambda mdl, xt, yt, **_kw: fit_predictive_model_authorized(mdl, xt, yt, spec_path=spec_path),
        local_n_jobs=1,
    )


def run_xauusd_scoped_research_benchmark(
    dataset: Dict[str, Any],
    output_dir: str,
    tasks: Optional[Sequence[str]] = None,
    model_families: Sequence[str] = ("RandomForest",),
    charter_path: Optional[str] = None,
    spec_path: Optional[str] = None,
    verify_source_file_checksum: bool = True,
    min_available_ram_mb: float = 256.0,
    release_bundles: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """
    Dedicated XAUUSD-only multi-task research execution entry point governed strictly by
    `xauusd_research_experiment_charter.json` (PINNED SHA256).
    Never unlocks generic training, FX pairs, `SCALPING`/`SHORT_HOLD`, `models/v2/`, or MT5 execution.
    """
    prov = dataset.get("provenance")
    style = str(dataset.get("style", ""))
    requested_tasks = list(tasks) if tasks is not None else list(DEFAULT_MULTI_TASK_BENCHMARK)
    if not model_families:
        raise EligibilityViolationError("model_families cannot be empty for scoped research benchmark.")
    if not requested_tasks:
        raise EligibilityViolationError("tasks cannot be empty for scoped research benchmark.")

    for fam in model_families:
        for t_name in requested_tasks:
            EligibilityEnforcer.assert_scoped_research_experiment_authorized(
                provenance=prov,
                style=style,
                task_name=t_name,
                model_family=fam,
                output_dir=output_dir,
                charter_path=charter_path,
                spec_path=spec_path,
                verify_source_file_checksum=verify_source_file_checksum,
            )

    if release_bundles:
        release_unused_bundles(*release_bundles)

    x_arr = np.asarray(dataset["X"])
    preflight = assert_training_resources_available(
        min_available_ram_mb=min_available_ram_mb,
        dataset_bytes=int(x_arr.nbytes),
    )
    out = _execute_multitask_benchmark_core(
        dataset=dataset,
        tasks=requested_tasks,
        model_families=model_families,
        fit_fn=lambda mdl, xt, yt, task_name, model_family: fit_scoped_research_model(
            mdl,
            xt,
            yt,
            provenance=prov,
            style=style,
            task_name=task_name,
            model_family=model_family,
            output_dir=output_dir,
            charter_path=charter_path,
            spec_path=spec_path,
            verify_source_file_checksum=verify_source_file_checksum,
        ),
        local_n_jobs=1,
    )
    out["authorization_scope"] = "SCOPED_XAUUSD_RESEARCH_CHARTER_ONLY"
    out["resource_preflight"] = preflight
    return out
