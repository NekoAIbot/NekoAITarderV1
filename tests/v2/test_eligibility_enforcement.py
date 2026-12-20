"""
FLUX V2.1 — Comprehensive Historical Eligibility & Causal Enforcement Test Suite
================================================================================
Verifies central EligibilityEnforcer, downstream module integration (data_pipeline,
feature_pipeline, label_engine, multi_timeframe_engine), and Colab notebook parity
using real accepted V2.1 Parquet datasets alongside deterministic synthetic fixtures.
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from scripts.v2 import eligibility_enforcer as enforcer_mod
from scripts.v2.data_pipeline import DataQualityEngine
from scripts.v2.eligibility_enforcer import (
    ANNUALIZATION_BARS_PER_YEAR,
    CANONICAL_GATE_SPEC_PATH,
    EligibilityEnforcer,
    EligibilityViolationError,
    PIP_SIZES,
    SourceProvenance,
    _is_expected_scheduled_closure,
)
from scripts.v2.feature_pipeline import CausalFeaturePipeline
from scripts.v2.label_engine import (
    CausalLabelEngine,
    LabelConfig,
    TradeDirection,
    purged_walk_forward_splits,
)
from scripts.v2.multi_timeframe_engine import Candle, MultiTimeframeEngine, Timeframe


REPO_ROOT = Path(__file__).resolve().parents[2]


class TestEligibilityEnforcement(unittest.TestCase):
    """End-to-end eligibility enforcement verification on real and synthetic data."""

    @classmethod
    def setUpClass(cls):
        cls.enforcer = EligibilityEnforcer(
            repo_root=str(REPO_ROOT),
            require_unlocked_gate=False,
            verify_manifests_on_init=True,
        )

    def test_01_valid_and_invalid_checksums_and_missing_dataset_fail_closed(self):
        """Real dataset checksum validates; tampered file and missing file fail closed."""
        bundle = self.enforcer.load_eligible_series(
            "USDCHF", "D1", mode="daily", start_utc="2026-11-01T00:00:00+00:00", verify_checksum=True
        )
        self.assertGreater(len(bundle), 5)
        self.assertEqual(len(bundle.provenance.sha256), 64)

        with tempfile.TemporaryDirectory() as tmpd:
            tampered_p = Path(tmpd) / "tampered.parquet"
            src_p = Path(bundle.provenance.source_path)
            # Write valid schema but single-row truncated parquet to alter SHA256 cleanly
            tbl = pq.read_table(src_p).slice(0, 10)
            pq.write_table(tbl, tampered_p)

            with self.assertRaises(EligibilityViolationError):
                self.enforcer.load_eligible_series(
                    "USDCHF",
                    "D1",
                    mode="daily",
                    filepath_override=str(tampered_p),
                    verify_checksum=True,
                )

            missing_p = Path(tmpd) / "does_not_exist.parquet"
            with self.assertRaises(EligibilityViolationError):
                self.enforcer.load_eligible_series(
                    "USDCHF",
                    "D1",
                    mode="daily",
                    filepath_override=str(missing_p),
                    verify_checksum=True,
                )

    def test_02_fail_closed_spec_gate_unknowns_and_strict_contracts(self):
        """Gate lock, unknown symbol/TF, pip mismatch, and missing timestamps fail closed."""
        with self.assertRaises(EligibilityViolationError):
            EligibilityEnforcer(repo_root=str(REPO_ROOT), require_unlocked_gate=True)

        with self.assertRaises(EligibilityViolationError):
            self.enforcer.load_eligible_series("NZDUSD", "H1")

        with self.assertRaises(EligibilityViolationError):
            self.enforcer.load_eligible_series("EURUSD", "W1")

        with self.assertRaises(EligibilityViolationError):
            self.enforcer.load_eligible_series("EURUSD", "D1", mode="dense_intraday")

        feat_pipe = CausalFeaturePipeline()
        with self.assertRaises(EligibilityViolationError):
            feat_pipe.compute_features([1.1] * 210, [1.2] * 210, [1.0] * 210, [1.1] * 210, strict_eligibility=True)

        lbl_engine = CausalLabelEngine(LabelConfig(pip_size=0.0001))
        xau_b = self.enforcer.load_eligible_series(
            "XAUUSD", "D1", mode="daily", start_utc="2026-10-01T00:00:00+00:00"
        )
        with self.assertRaises(EligibilityViolationError):
            lbl_engine.generate_labels_from_bundle(xau_b, strict_pip_size=True)

    def test_03_pre1999_backfill_exclusion_real_fx_intraday(self):
        """Real EURUSD H4 around 1998-12-30..1999-01-06 excludes pre-1999 D1 backfill."""
        b = self.enforcer.load_eligible_series(
            "EURUSD",
            "H4",
            mode="all_genuine_intraday",
            start_utc="1998-12-01T00:00:00+00:00",
            end_utc="1999-01-10T00:00:00+00:00",
            verify_checksum=True,
        )
        ts_1999 = int(datetime(1999, 1, 1, tzinfo=timezone.utc).timestamp())
        pre_mask = b.timestamps_utc < ts_1999
        post_mask = b.timestamps_utc >= ts_1999
        self.assertTrue(np.any(pre_mask))
        self.assertTrue(np.any(post_mask))
        self.assertFalse(np.any(b.is_eligible[pre_mask]))
        self.assertTrue(np.all(b.is_eligible[post_mask]))
        # Transition bar on 1999-01-04 marks continuity boundary after excluded backfill
        first_elig_idx = int(np.where(b.is_eligible)[0][0])
        self.assertTrue(b.is_discontinuity[first_elig_idx])

    def test_04_flat_d1_and_saturday_exclusions_real_datasets(self):
        """Reconciled flat vol=1 D1 exclusions (USDCHF, USDJPY, EURUSD, GBPUSD, XAUUSD) & Sat D1."""
        # USDCHF D1: pre-1987 flat + post-1986 5 flat + 2009-10-31 Sat
        b_chf = self.enforcer.load_eligible_series("USDCHF", "D1", mode="daily", verify_checksum=True)
        pre87 = b_chf.timestamps_utc < int(datetime(1987, 1, 1, tzinfo=timezone.utc).timestamp())
        self.assertEqual(int(np.sum(pre87)), 4003)
        self.assertFalse(np.any(b_chf.is_eligible[pre87]))
        for d_iso in ["1987-01-22", "1987-05-07", "1988-06-15", "1988-11-03", "1999-06-06", "2009-10-31"]:
            ep = int(datetime.fromisoformat(d_iso + "T00:00:00+00:00").timestamp())
            idx = int(np.where(b_chf.timestamps_utc == ep)[0][0])
            self.assertFalse(b_chf.is_eligible[idx], f"USDCHF D1 {d_iso} should be excluded")

        # USDJPY D1: pre-1987 flat + 9 post-1986 flat
        b_jpy = self.enforcer.load_eligible_series("USDJPY", "D1", mode="daily", verify_checksum=True)
        for d_iso in ["1987-01-22", "1988-12-25", "1990-12-24", "1992-03-24", "2000-12-31"]:
            ep = int(datetime.fromisoformat(d_iso + "T00:00:00+00:00").timestamp())
            idx = int(np.where(b_jpy.timestamps_utc == ep)[0][0])
            self.assertFalse(b_jpy.is_eligible[idx], f"USDJPY D1 {d_iso} should be excluded")

        # EURUSD D1: pre-1989 + 2006-12-31
        b_eur = self.enforcer.load_eligible_series("EURUSD", "D1", mode="daily", verify_checksum=True)
        pre89 = b_eur.timestamps_utc < int(datetime(1989, 1, 1, tzinfo=timezone.utc).timestamp())
        self.assertFalse(np.any(b_eur.is_eligible[pre89]))
        ep_06 = int(datetime(2006, 12, 31, tzinfo=timezone.utc).timestamp())
        self.assertFalse(b_eur.is_eligible[np.where(b_eur.timestamps_utc == ep_06)[0][0]])

        # GBPUSD D1: 2000-12-31 NYE flat bar
        b_gbp = self.enforcer.load_eligible_series("GBPUSD", "D1", mode="daily", verify_checksum=True)
        ep_00 = int(datetime(2000, 12, 31, tzinfo=timezone.utc).timestamp())
        self.assertFalse(b_gbp.is_eligible[np.where(b_gbp.timestamps_utc == ep_00)[0][0]])

        # XAUUSD D1: all 5 flat vol=1 bars excluded
        b_xau = self.enforcer.load_eligible_series("XAUUSD", "D1", mode="daily", verify_checksum=True)
        for d_iso in ["2013-06-10", "2013-06-11", "2013-06-12", "2014-01-12", "2021-12-24"]:
            ep = int(datetime.fromisoformat(d_iso + "T00:00:00+00:00").timestamp())
            idx = int(np.where(b_xau.timestamps_utc == ep)[0][0])
            self.assertFalse(b_xau.is_eligible[idx], f"XAUUSD D1 {d_iso} should be excluded")

        # DataQualityEngine fail_on_flat_bars=True check
        qc = DataQualityEngine()
        rep, _ = qc.validate_series([1000, 1060], [1.1, 1.2], [1.1, 1.25], [1.1, 1.15], [1.1, 1.22], fail_on_flat_bars=True)
        self.assertEqual(rep.status, "FAILED")
        self.assertEqual(rep.flat_bar_indices, [0])

    def test_05_sparse_regime_treatment_audusd_vs_eurusd(self):
        """AUDUSD flags 1999-2002 sparse and excludes in dense_intraday; starts clean >= 2003-01-01."""
        b_dense = self.enforcer.load_eligible_series(
            "AUDUSD",
            "H1",
            mode="dense_intraday",
            start_utc="1999-01-01T00:00:00+00:00",
            end_utc="2003-01-15T00:00:00+00:00",
        )
        t_2003 = int(datetime(2003, 1, 1, tzinfo=timezone.utc).timestamp())
        m_pre03 = b_dense.timestamps_utc < t_2003
        m_2003 = b_dense.timestamps_utc >= t_2003
        self.assertTrue(np.all(b_dense.is_sparse_regime[m_pre03]))
        self.assertFalse(np.any(b_dense.is_eligible[m_pre03]))
        self.assertTrue(np.all(b_dense.is_eligible[m_2003]))
        self.assertFalse(np.any(b_dense.is_sparse_regime[m_2003]))

        # In all_genuine_intraday mode, sparse bars stay eligible while remaining flagged
        b_all = self.enforcer.load_eligible_series(
            "AUDUSD",
            "H1",
            mode="all_genuine_intraday",
            start_utc="2002-12-01T00:00:00+00:00",
            end_utc="2003-01-10T00:00:00+00:00",
        )
        self.assertTrue(np.all(b_all.is_eligible))
        self.assertTrue(np.any(b_all.is_sparse_regime))

    def test_06_gap_crossing_feature_and_label_invalidation(self):
        """Real XAUUSD July 2011 outage & synthetic gaps invalidate crossing features & labels."""
        # 1. Real XAUUSD H1 spanning 2011-06-20 .. 2011-08-05 (outage 2011-07-01T20:59 .. 2011-07-14T07:43)
        b_xau = self.enforcer.load_eligible_series(
            "XAUUSD",
            "H1",
            mode="all_genuine_intraday",
            start_utc="2011-06-15T00:00:00+00:00",
            end_utc="2011-08-10T00:00:00+00:00",
        )
        self.assertGreater(int(np.sum(b_xau.is_discontinuity)), 0)
        disc_idx = int(np.where(b_xau.is_discontinuity)[0][0])

        feat_pipe = CausalFeaturePipeline()
        _, feat_mat, feat_idx = feat_pipe.compute_features_from_bundle(b_xau, warmup_bars=20)
        self.assertGreater(len(feat_mat), 0)
        # Zero valid feature rows may cross the July 2011 outage (SMA200 resets across break -> 200 post-gap bars invalidated)
        for bad_bar in range(disc_idx, disc_idx + 200):
            self.assertNotIn(bad_bar, feat_idx, f"Feature at {bad_bar} leaked across July 2011 outage!")
        self.assertGreaterEqual(feat_idx[-1], disc_idx + 250)

        # Labels with hold_bars=5: signals [disc_idx - 5 .. disc_idx - 1] cross into gap and must be absent
        lbl_engine = CausalLabelEngine(LabelConfig(pip_size=0.01, hold_bars=5, min_volatility_pips=1.0))
        outcomes = lbl_engine.generate_labels_from_bundle(b_xau, strict_pip_size=True)
        sig_bars = {o.signal_bar for o in outcomes}
        for cross_sig in range(disc_idx - 5, disc_idx):
            self.assertNotIn(cross_sig, sig_bars, f"Label at {cross_sig} crossed XAUUSD 2011-07 outage!")

        # 2. Synthetic deterministic multi-day gap test on generate_labels + compute_features
        n = 500
        ts = [1700000000 + i * 3600 for i in range(n)]
        # Inject 5-day gap between bar 249 and bar 250
        for i in range(250, n):
            ts[i] += 5 * 86400
        opens = [1.1000] * n
        highs = [1.1020] * n
        lows = [1.0980] * n
        closes = [1.1010] * n
        _, _, f_valid = feat_pipe.compute_features(
            opens, highs, lows, closes, warmup_bars=20, timestamps=ts,
            eligibility_mask=[True] * n, discontinuity_mask=[False] * n, max_gap_seconds=4 * 3600
        )
        self.assertIn(249, f_valid)
        self.assertTrue(all(idx not in range(250, 449) for idx in f_valid))
        self.assertIn(450, f_valid)

        syn_lbl = CausalLabelEngine(LabelConfig(pip_size=0.0001, hold_bars=3, min_volatility_pips=1.0))
        outs_syn = syn_lbl.generate_labels(
            opens, highs, lows, closes, volatilities=[0.0030] * n, timestamps=ts,
            eligibility_mask=[True] * n, discontinuity_mask=[False] * n, max_gap_seconds=4 * 3600
        )
        syn_sigs = {o.signal_bar for o in outs_syn}
        for bad_s in (247, 248, 249):
            self.assertNotIn(bad_s, syn_sigs)
        self.assertIn(250, syn_sigs)

    def test_07_usdchf_m1_2002_gap_vs_intact_h1(self):
        """USDCHF M1 flags 2002-07 outage while track=auto USDCHF H1 selects intact native."""
        b_m1 = self.enforcer.load_eligible_series(
            "USDCHF",
            "M1",
            mode="all_genuine_intraday",
            start_utc="2002-06-30T23:45:00+00:00",
            end_utc="2002-07-08T00:15:00+00:00",
        )
        self.assertEqual(b_m1.provenance.track, "processed_native")
        self.assertEqual(int(np.sum(b_m1.is_discontinuity)), 1)

        b_h1 = self.enforcer.load_eligible_series(
            "USDCHF",
            "H1",
            mode="all_genuine_intraday",
            start_utc="2002-07-01T00:00:00+00:00",
            end_utc="2002-07-07T23:00:00+00:00",
        )
        self.assertEqual(b_h1.provenance.track, "processed_native")
        self.assertGreater(len(b_h1), 100)
        self.assertEqual(b_h1.provenance.discontinuity_count, 0)

    def test_08_eurusd_april_2009_source_selection(self):
        """EURUSD auto track fills 2009-04-01 via complete_derived_from_M1 while native exposes gap."""
        b_auto = self.enforcer.load_eligible_series(
            "EURUSD",
            "H1",
            track="auto",
            start_utc="2009-03-31T00:00:00+00:00",
            end_utc="2009-04-02T23:00:00+00:00",
        )
        self.assertEqual(b_auto.provenance.track, "complete_derived_from_M1")
        # 3 full days: 24 + 24 + 24 = 72 bars
        self.assertEqual(len(b_auto), 72)
        self.assertEqual(b_auto.provenance.discontinuity_count, 0)

        b_nat = self.enforcer.load_eligible_series(
            "EURUSD",
            "H1",
            track="native",
            start_utc="2009-03-31T00:00:00+00:00",
            end_utc="2009-04-02T23:00:00+00:00",
        )
        self.assertEqual(b_nat.provenance.track, "processed_native")
        self.assertEqual(len(b_nat), 48)
        self.assertEqual(b_nat.provenance.discontinuity_count, 1)

    def test_09_nov23_incomplete_right_edge_bucket_removal(self):
        """Incomplete Nov 23 derived buckets (AUDUSD, USDJPY, USDCHF) are removed cleanly."""
        for sym, tf in [("AUDUSD", "M15"), ("AUDUSD", "D1"), ("USDJPY", "M5"), ("USDJPY", "D1"), ("USDCHF", "D1")]:
            mode = "daily" if tf == "D1" else "dense_intraday"
            b_trim = self.enforcer.load_eligible_series(
                sym, tf, mode=mode, track="derived", start_utc="2026-11-20T00:00:00+00:00", trim_incomplete=True
            )
            nov23_ts = int(datetime(2026, 11, 23, 0, 0, tzinfo=timezone.utc).timestamp())
            if tf == "D1":
                self.assertLess(int(b_trim.timestamps_utc[-1]), nov23_ts, f"{sym} D1 Nov 23 partial not trimmed")
            self.assertEqual(b_trim.provenance.incomplete_trimmed_rows, 1, f"{sym} {tf} expected 1 trimmed tail row")

            b_untrim = self.enforcer.load_eligible_series(
                sym, tf, mode=mode, track="derived", start_utc="2026-11-20T00:00:00+00:00", trim_incomplete=False
            )
            self.assertTrue(b_untrim.is_incomplete_bucket[-1])
            self.assertFalse(b_untrim.is_eligible[-1])

    def test_10_utc_point_in_time_mtf_alignment_gbpusd(self):
        """Multi-timeframe aligned loader clamps GBPUSD to Nov 20 M1 cutoff; MTF blocks future candles."""
        bundles = self.enforcer.load_multi_timeframe_aligned(
            "GBPUSD",
            timeframes=["M1", "M5", "H1", "D1"],
            start_utc="2026-11-18T00:00:00+00:00",
        )
        m1_max = bundles["M1"].provenance.max_utc
        self.assertLessEqual(m1_max, datetime(2026, 11, 20, 21, 54, tzinfo=timezone.utc))
        for tf, b in bundles.items():
            self.assertLessEqual(b.provenance.max_utc, datetime(2026, 11, 20, 21, 54, tzinfo=timezone.utc))

        # Evaluate at 2026-11-20T11:30:00+00:00 -> completed H1 cannot exceed 10:00..11:00 (available_at=11:00)
        eval_dt = datetime(2026, 11, 20, 11, 30, tzinfo=timezone.utc)
        mtf = MultiTimeframeEngine(pip_size=0.0001)
        snap = mtf.extract_from_aligned_bundles(bundles, eval_dt=eval_dt)
        h1_c = snap.states[Timeframe.H1].last_completed_candle
        self.assertIsNotNone(h1_c)
        self.assertEqual(h1_c.start_dt, datetime(2026, 11, 20, 10, 0, tzinfo=timezone.utc))
        self.assertLessEqual(h1_c.available_at, eval_dt)
        self.assertIsNotNone(snap.states[Timeframe.H1].forming_candle)
        self.assertEqual(snap.states[Timeframe.H1].forming_candle.eval_dt, eval_dt)

        feats, avails = mtf.generate_causal_multi_timeframe_features([], eval_dt, aligned_bundles=bundles)
        self.assertIn("h1_has_completed_candle", feats)
        self.assertTrue(all(t <= eval_dt for t in avails.values()))

    def test_11_cross_asset_synchronization_respects_xauusd_nov20(self):
        """Cross-asset H1 bundle clamps AUDUSD and USDJPY strictly to XAUUSD Nov 20 21:00Z."""
        panel = self.enforcer.load_cross_asset_synchronized(
            symbols=["XAUUSD", "AUDUSD", "USDJPY"],
            timeframe="H1",
            start_utc="2026-11-18T00:00:00+00:00",
        )
        target_ceil = datetime(2026, 11, 20, 21, 0, tzinfo=timezone.utc)
        for sym, b in panel.items():
            self.assertEqual(b.provenance.max_utc, target_ceil, f"{sym} exceeded XAUUSD cross-asset endpoint!")

    def test_12_colab_notebook_to_central_pipeline_parity(self):
        """Colab notebook cells produce identical X, y, net_pnls, pip scaling & enforce locked gate."""
        nb_path = REPO_ROOT / "research" / "v2" / "notebooks" / "FLUX_V2_COLAB_GPU_TRAINING.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        ns = {"__name__": "__main__", "os": os, "sys": sys, "gc": __import__("gc"), "hw_profile": {}}
        # Execute Cells 5, 7, 9, 11, 13 cleanly (skip pip / colab drive mount)
        for cell_idx in (5, 7, 9, 11, 13):
            code = "".join(nb["cells"][cell_idx]["source"])
            exec(compile(code, f"colab_cell_{cell_idx}", "exec"), ns)

        # Build XAUUSD H4 via Colab helper (using bounded enforcer slice indirectly via direct bundle equivalence)
        b = ns["enforcer"].load_eligible_series("XAUUSD", "H4", mode="dense_intraday")
        fp = CausalFeaturePipeline()
        f_names, f_mat, f_idx = fp.compute_features_from_bundle(b, warmup_bars=200)
        cfg = LabelConfig(direction=TradeDirection.LONG, pip_size=0.01, min_volatility_pips=5.0)
        le = CausalLabelEngine(cfg)
        outs = le.generate_labels_from_bundle(b, strict_pip_size=True)
        by_bar = {bar: r for r, bar in enumerate(f_idx)}
        paired = [(by_bar[o.signal_bar], o) for o in outs if o.signal_bar in by_bar]

        colab_ds = ns["build_research_dataset"]("XAUUSD", "H4", mode="dense_intraday", label_config=cfg)
        self.assertEqual(colab_ds["pip_size"], 0.01)
        self.assertEqual(colab_ds["provenance"].sha256, b.provenance.sha256)
        self.assertEqual(colab_ds["feature_names"], f_names)
        self.assertEqual(len(colab_ds["X"]), len(paired))
        np.testing.assert_allclose(colab_ds["X"], np.asarray([f_mat[r] for r, _ in paired]))
        np.testing.assert_array_equal(colab_ds["y"], np.asarray([o.target for _, o in paired]))
        np.testing.assert_allclose(colab_ds["net_pnls"], np.asarray([o.net_pnl_pips for _, o in paired]))

        # Verify locked training gate refusal inside notebook walk-forward function
        with self.assertRaises(EligibilityViolationError):
            ns["run_walk_forward_benchmark"](colab_ds)

        # Verify purged_walk_forward_splits produces zero exit-to-test boundary overlap
        folds = purged_walk_forward_splits(
            colab_ds["signal_timestamps_utc"],
            colab_ds["exit_timestamps_utc"],
            n_splits=4,
            embargo_seconds=4 * 3600,
        )
        self.assertEqual(len(folds), 4)
        for tr_i, te_i in folds:
            max_tr_exit = int(np.max(colab_ds["exit_timestamps_utc"][tr_i]))
            min_te_sig = int(np.min(colab_ds["signal_timestamps_utc"][te_i]))
            self.assertLess(max_tr_exit, min_te_sig - 4 * 3600 + 1)

        # Verify timeframe-aware Sharpe distinguishes H4 vs D1 when timestamps omitted
        probs = np.full(len(colab_ds["y"]), 0.65)
        m_h4 = ns["evaluate_predictions"](colab_ds["y"], probs, colab_ds["net_pnls"], timeframe="H4")
        m_d1 = ns["evaluate_predictions"](colab_ds["y"], probs, colab_ds["net_pnls"], timeframe="D1")
        self.assertIn(str(ANNUALIZATION_BARS_PER_YEAR["H4"]), m_h4["sharpe_annualization_basis"])
        self.assertNotAlmostEqual(m_h4["sharpe"], m_d1["sharpe"])

    def test_13_holiday_and_session_calendar_continuity(self):
        """A. Normal weekends/holidays (Christmas/New Year/Good Friday/US Jul 4) preserve SMA200 & ATR; real outages still break."""
        # 1. EURUSD D1 across Christmas/New Year 2022-2023 + Good Friday 2020 must have 0 discontinuities
        b_eur_d1 = self.enforcer.load_eligible_series(
            "EURUSD", "D1", mode="daily", start_utc="2020-01-01T00:00:00+00:00", end_utc="2023-06-01T00:00:00+00:00"
        )
        self.assertEqual(b_eur_d1.provenance.discontinuity_count, 0)
        fp = CausalFeaturePipeline()
        _, _, f_eur_d1 = fp.compute_features_from_bundle(b_eur_d1, warmup_bars=200)
        # Every bar after initial 200-bar warmup must remain valid continuously across Dec 25, Jan 1, Good Friday
        self.assertEqual(len(f_eur_d1), len(b_eur_d1) - 200)

        # 2. XAUUSD D1 across Christmas/New Year/Jul 4 (2018-01..2022-12; ignoring 2021-12-24 isolated flat bar without SMA200 reset)
        b_xau_d1 = self.enforcer.load_eligible_series(
            "XAUUSD", "D1", mode="daily", start_utc="2018-01-01T00:00:00+00:00", end_utc="2023-06-01T00:00:00+00:00"
        )
        self.assertEqual(b_xau_d1.provenance.discontinuity_count, 0)
        # 2017-07-03..2017-07-05 (US Jul 4 Gold closure) must NOT reset
        b_jul4 = self.enforcer.load_eligible_series(
            "XAUUSD", "D1", mode="daily", start_utc="2017-07-01T00:00:00+00:00", end_utc="2017-07-08T00:00:00+00:00"
        )
        self.assertEqual(b_jul4.provenance.discontinuity_count, 0)

        # 3. XAUUSD H4 across 2018-01..2026-11 preserves weekends, Christmas, New Year, Good Friday continuously
        b_xau_h4 = self.enforcer.load_eligible_series(
            "XAUUSD", "H4", mode="dense_intraday", start_utc="2018-01-01T00:00:00+00:00"
        )
        self.assertEqual(b_xau_h4.provenance.discontinuity_count, 0)
        le = CausalLabelEngine(LabelConfig(pip_size=0.01, min_volatility_pips=1.0))
        atr_h4 = le.calculate_atr(
            b_xau_h4.highs, b_xau_h4.lows, b_xau_h4.closes,
            eligibility_mask=b_xau_h4.is_eligible, discontinuity_mask=b_xau_h4.is_discontinuity,
        )
        # ATR remains finite on every eligible bar >= 15 across holidays & weekends, and NaN on excluded bars
        self.assertFalse(any(np.isnan(atr_h4[i]) for i in range(15, len(atr_h4)) if b_xau_h4.is_eligible[i]))
        self.assertTrue(all(np.isnan(atr_h4[i]) for i in range(len(atr_h4)) if not b_xau_h4.is_eligible[i]))

        # 4. Genuine missing sessions & outages MUST still trigger is_discontinuity=True:
        # EURUSD H4/D1 missing Friday 2013-03-01, XAUUSD H4 2017-06-26 outage, XAUUSD D1 2017-08-29..30 outage
        b_eur_13 = self.enforcer.load_eligible_series(
            "EURUSD", "H4", mode="dense_intraday", start_utc="2013-02-27T00:00:00+00:00", end_utc="2013-03-05T00:00:00+00:00"
        )
        self.assertEqual(b_eur_13.provenance.discontinuity_count, 1)
        b_xau_17_h4 = self.enforcer.load_eligible_series(
            "XAUUSD", "H4", mode="dense_intraday", start_utc="2017-06-25T00:00:00+00:00", end_utc="2017-06-28T00:00:00+00:00"
        )
        self.assertEqual(b_xau_17_h4.provenance.discontinuity_count, 1)
        b_xau_17_d1 = self.enforcer.load_eligible_series(
            "XAUUSD", "D1", mode="daily", start_utc="2017-08-24T00:00:00+00:00", end_utc="2017-09-05T00:00:00+00:00"
        )
        self.assertGreaterEqual(b_xau_17_d1.provenance.discontinuity_count, 1)

    def test_14_fail_closed_direct_callers_provenance_and_manifests(self):
        """B. Direct unmasked calls, omitted masks on XAUUSD 2011-07 outage, missing provenance/manifest fail closed."""
        fp = CausalFeaturePipeline()
        le = CausalLabelEngine(LabelConfig(pip_size=0.01, hold_bars=5, min_volatility_pips=1.0))

        # Direct call without masks fails closed
        with self.assertRaises(EligibilityViolationError):
            fp.compute_features([1.1] * 210, [1.2] * 210, [1.0] * 210, [1.1] * 210)
        with self.assertRaises(EligibilityViolationError):
            le.generate_labels([1.1] * 30, [1.2] * 30, [1.0] * 30, [1.1] * 30)

        # Reproduce XAUUSD July 2011 outage with timestamps passed while omitting masks -> MUST fail closed
        b_xau = self.enforcer.load_eligible_series(
            "XAUUSD", "H1", mode="dense_intraday", start_utc="2011-06-15T00:00:00+00:00", end_utc="2011-08-10T00:00:00+00:00"
        )
        with self.assertRaises(EligibilityViolationError):
            fp.compute_features(b_xau.opens, b_xau.highs, b_xau.lows, b_xau.closes, timestamps=b_xau.timestamps_utc)
        with self.assertRaises(EligibilityViolationError):
            le.generate_labels(b_xau.opens, b_xau.highs, b_xau.lows, b_xau.closes, timestamps=b_xau.timestamps_utc)

        # Missing or incomplete provenance fails closed
        with self.assertRaises(EligibilityViolationError):
            fp.compute_features_from_bundle(None)
        with self.assertRaises(EligibilityViolationError):
            le.generate_labels_from_bundle(None)
        bad_prov = SourceProvenance(
            symbol="XAUUSD", timeframe="H1", track="processed_native", source_path="x",
            sha256="SHORT_HASH", spec_version="FLUX_V2.1_ELIGIBILITY_SPEC_1.1",
            min_utc=datetime(2020, 1, 1, tzinfo=timezone.utc),
            max_utc=datetime(2020, 1, 2, tzinfo=timezone.utc),
            aligned_cutoff_utc=None, total_raw_rows=10, eligible_rows=10,
            sparse_rows=0, discontinuity_count=0, incomplete_trimmed_rows=0,
            exclusion_reasons=(), pip_size=0.01,
        )
        with self.assertRaises(EligibilityViolationError):
            fp.compute_features(
                b_xau.opens, b_xau.highs, b_xau.lows, b_xau.closes,
                timestamps=b_xau.timestamps_utc, eligibility_mask=b_xau.is_eligible,
                discontinuity_mask=b_xau.is_discontinuity, provenance=bad_prov, require_provenance=True,
            )

        # Missing manifest in manifest_references fails closed on init
        with tempfile.TemporaryDirectory() as tmpd:
            spec_copy = json.loads((REPO_ROOT / "data/v2/v2.1_expanded/forensic_audit/research_eligibility_spec.json").read_text(encoding="utf-8"))
            spec_copy["manifest_references"] = ["data/v2/nonexistent_manifest.json"]
            sp = Path(tmpd) / "spec_missing_man.json"
            sp.write_text(json.dumps(spec_copy), encoding="utf-8")
            with self.assertRaises(EligibilityViolationError):
                EligibilityEnforcer(spec_path=str(sp), repo_root=str(REPO_ROOT), verify_manifests_on_init=True)

            # Uncatalogued D1 flat bar dynamically rejected by EligibilityEnforcer & DataQualityEngine
            tp = Path(tmpd) / "flat_d1.parquet"
            import pyarrow as pa
            pq.write_table(pa.table({
                "timestamp_utc": ["2024-06-03T00:00:00+00:00", "2024-06-04T00:00:00+00:00"],
                "open": [1.08, 1.08], "high": [1.09, 1.08], "low": [1.07, 1.08],
                "close": [1.085, 1.08], "volume": [100.0, 1.0], "spread": [0.0001, 0.0001],
            }), tp)
            b_flat = self.enforcer.load_eligible_series("EURUSD", "D1", mode="daily", filepath_override=str(tp), verify_checksum=False)
            self.assertTrue(bool(b_flat.is_eligible[0]))
            self.assertFalse(bool(b_flat.is_eligible[1]))

        qc = DataQualityEngine()
        rep_d1, _ = qc.validate_series([1000, 87400], [1.1, 1.1], [1.2, 1.1], [1.0, 1.1], [1.15, 1.1], timeframe="D1")
        self.assertEqual(rep_d1.status, "FAILED")
        self.assertEqual(rep_d1.flat_bar_indices, [1])

        # Explicitly separated low-level pure-math utilities run cleanly for isolated arithmetic
        _, m_raw, _ = fp.compute_features_unvalidated_math_only([1.1] * 210, [1.2] * 210, [1.0] * 210, [1.1] * 210, warmup_bars=200)
        self.assertEqual(len(m_raw), 10)
        l_raw = le.generate_labels_unvalidated_math_only([1.1] * 10, [1.2] * 10, [1.0] * 10, [1.1] * 10, volatilities=[0.05] * 10)
        self.assertGreater(len(l_raw), 0)

    def test_15_daily_session_aggregation_and_734_bar_eurusd(self):
        """C. Reproduce EURUSD 1999-01-04 (734 M1 bars) completed D1 without quota fabrication, while rejecting partial/interrupted days."""
        mtf = MultiTimeframeEngine(pip_size=0.0001)

        # 1. Exact EURUSD 1999-01-04 (734 valid genuine M1 bars; continuous into 1999-01-05)
        b_990104 = self.enforcer.load_eligible_series(
            "EURUSD", "M1", mode="all_genuine_intraday",
            start_utc="1999-01-04T00:00:00+00:00", end_utc="1999-01-04T23:59:00+00:00",
        )
        self.assertEqual(len(b_990104), 734)
        c_day = b_990104.to_candles(completed_only=True)
        d1_closed = mtf.aggregate_m1_to_timeframe(c_day, Timeframe.D1, eval_dt=datetime(1999, 1, 5, 0, 0, tzinfo=timezone.utc))
        self.assertEqual(len(d1_closed), 1)
        self.assertTrue(d1_closed[0].is_completed)
        self.assertEqual(d1_closed[0].open, c_day[0].open)
        self.assertEqual(d1_closed[0].close, c_day[-1].close)
        self.assertEqual(d1_closed[0].high, max(c.high for c in c_day))
        self.assertEqual(d1_closed[0].low, min(c.low for c in c_day))
        # Mid-session before close -> still 0 completed D1 bars
        self.assertEqual(len(mtf.aggregate_m1_to_timeframe(c_day, Timeframe.D1, eval_dt=datetime(1999, 1, 4, 20, 0, tzinfo=timezone.utc))), 0)

        # Also when M1 stream continues into 1999-01-05 without eval_dt -> 1999-01-04 D1 is completed
        b_99_2d = self.enforcer.load_eligible_series(
            "EURUSD", "M1", mode="all_genuine_intraday",
            start_utc="1999-01-04T00:00:00+00:00", end_utc="1999-01-05T02:00:00+00:00",
        )
        d1_stream = mtf.aggregate_m1_to_timeframe(b_99_2d.to_candles(completed_only=True), Timeframe.D1)
        self.assertEqual([c.start_dt for c in d1_stream], [datetime(1999, 1, 4, 0, 0, tzinfo=timezone.utc)])

        # 2. Normal 1440-bar full session & shortened completed session (1020 bars ending 17:00Z holiday eve)
        def _mk_m1(start_dt: datetime, mins: int, step_min: int = 1):
            out = []
            for k in range(mins):
                s = start_dt + timedelta(minutes=k * step_min)
                e = s + timedelta(minutes=1)
                out.append(Candle(Timeframe.M1, s, e, 1.1, 1.101, 1.099, 1.1005, 10.0, 0.0001, True, e))
            return out

        full_day = _mk_m1(datetime(2024, 6, 10, 0, 0, tzinfo=timezone.utc), 1440)
        self.assertEqual(len(mtf.aggregate_m1_to_timeframe(full_day, Timeframe.D1)), 1)

        short_hol_eve = _mk_m1(datetime(2024, 12, 24, 0, 0, tzinfo=timezone.utc), 1020)
        self.assertEqual(len(mtf.aggregate_m1_to_timeframe(short_hol_eve, Timeframe.D1, eval_dt=datetime(2024, 12, 25, 0, 0, tzinfo=timezone.utc))), 1)

        # 3. Incomplete trailing session (Nov 23 AUDUSD 935 M1 bars with no later session / eval_dt) -> MUST return 0 completed D1
        b_aud_nov23 = self.enforcer.load_eligible_series(
            "AUDUSD", "M1", mode="dense_intraday", start_utc="2026-11-23T00:00:00+00:00", end_utc="2026-11-23T23:59:00+00:00"
        )
        c_nov23 = b_aud_nov23.to_candles(completed_only=True)
        self.assertEqual(len(c_nov23), 935)
        self.assertEqual(len(mtf.aggregate_m1_to_timeframe(c_nov23, Timeframe.D1)), 0)
        self.assertEqual(len(mtf.aggregate_m1_to_timeframe(c_nov23, Timeframe.D1, eval_dt=datetime(2026, 11, 23, 15, 35, tzinfo=timezone.utc))), 0)

        # 4. Session with genuine 4-hour internal outage (even when eval_dt >= next day) -> MUST return 0 completed D1
        broken_day = _mk_m1(datetime(2024, 6, 11, 0, 0, tzinfo=timezone.utc), 480) + _mk_m1(datetime(2024, 6, 11, 12, 5, tzinfo=timezone.utc), 600)
        self.assertEqual(len(mtf.aggregate_m1_to_timeframe(broken_day, Timeframe.D1, eval_dt=datetime(2024, 6, 12, 0, 0, tzinfo=timezone.utc))), 0)

    def test_16_hardened_colab_gate_and_diagnostic_separation(self):
        """D. Notebook training/export entry points enforce authoritative disk spec regardless of TRAINING_AUTHORIZED."""
        nb_path = REPO_ROOT / "research" / "v2" / "notebooks" / "FLUX_V2_COLAB_GPU_TRAINING.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        ns = {"__name__": "__main__", "os": os, "sys": sys, "gc": __import__("gc"), "hw_profile": {}}
        for cell_idx in (5, 7, 9, 11, 13, 15):
            exec(compile("".join(nb["cells"][cell_idx]["source"]), f"colab_cell_{cell_idx}", "exec"), ns)

        # Gate-locked read-only diagnostics operate cleanly
        ds = ns["build_research_dataset"]("EURUSD", "H4", mode="dense_intraday")
        self.assertGreater(len(ds["X"]), 30000)

        # 1. Locked spec + TRAINING_AUTHORIZED = False -> REJECTS both benchmark & export
        ns["TRAINING_AUTHORIZED"] = False
        with self.assertRaises(EligibilityViolationError):
            ns["run_walk_forward_benchmark"](ds)
        with tempfile.TemporaryDirectory() as tmpd:
            with self.assertRaises(EligibilityViolationError):
                ns["export_v2_champion"](None, ds["feature_names"], {}, ds["provenance"], export_dir=tmpd)

        # 2. Exact previously demonstrated bypass: Locked spec + TRAINING_AUTHORIZED = True -> MUST STILL REJECT
        ns["TRAINING_AUTHORIZED"] = True
        try:
            with self.assertRaises(EligibilityViolationError):
                ns["run_walk_forward_benchmark"](ds)
            with tempfile.TemporaryDirectory() as tmpd:
                with self.assertRaises(EligibilityViolationError):
                    ns["export_v2_champion"](None, ds["feature_names"], {}, ds["provenance"], export_dir=tmpd)

            # 3. Missing spec & invalid spec paths -> REJECT
            with tempfile.TemporaryDirectory() as tmpd:
                missing_sp = str(Path(tmpd) / "missing_spec.json")
                with self.assertRaises(EligibilityViolationError):
                    ns["run_walk_forward_benchmark"](ds, spec_path=missing_sp)
                with self.assertRaises(EligibilityViolationError):
                    ns["export_v2_champion"](None, ds["feature_names"], {}, ds["provenance"], export_dir=tmpd, spec_path=missing_sp)

                bad_sp = Path(tmpd) / "invalid_spec.json"
                bad_sp.write_text('{"training_gate_status": "UNLOCKED"}', encoding="utf-8")
                with self.assertRaises(EligibilityViolationError):
                    ns["run_walk_forward_benchmark"](ds, spec_path=str(bad_sp))
                with self.assertRaises(EligibilityViolationError):
                    ns["export_v2_champion"](None, ds["feature_names"], {}, ds["provenance"], export_dir=tmpd, spec_path=str(bad_sp))
        finally:
            ns["TRAINING_AUTHORIZED"] = False

    def test_17_holiday_adjacent_intraday_outages_and_closures(self):
        """Reproduce and enforce all 3 holiday-adjacent intraday outage cases vs scheduled closures."""
        def _ep(s: str) -> int:
            return int(datetime.fromisoformat(s).timestamp())

        # Exact 3 previously over-masked holiday-adjacent intraday H1 outages MUST flag is_discontinuity
        outage_cases = [
            ("XAUUSD", "H1", "2024-07-04T23:00:00+00:00", "2024-07-05T07:00:00+00:00"),
            ("EURUSD", "H1", "2024-12-26T00:00:00+00:00", "2024-12-26T07:00:00+00:00"),
            ("XAUUSD", "H1", "2024-11-28T00:00:00+00:00", "2024-11-28T16:00:00+00:00"),
        ]
        for sym, tf, s0, s1 in outage_cases:
            self.assertFalse(
                _is_expected_scheduled_closure(sym, tf, _ep(s0), _ep(s1)),
                f"Expected abnormal outage flagged as discontinuity for {sym} {tf} {s0}->{s1}",
            )

        # Nearby legitimate scheduled closures MUST preserve continuity
        scheduled_cases = [
            ("XAUUSD", "H1", "2024-07-04T17:00:00+00:00", "2024-07-04T22:00:00+00:00"),  # US Jul 4 early close
            ("XAUUSD", "H1", "2024-11-28T18:00:00+00:00", "2024-11-28T23:00:00+00:00"),  # US Thanksgiving early close
            ("XAUUSD", "H1", "2018-12-24T18:00:00+00:00", "2018-12-26T04:00:00+00:00"),  # Delayed Dec 26 open from Dec 24 close
            ("EURUSD", "H1", "2018-12-24T18:00:00+00:00", "2018-12-26T04:00:00+00:00"),
            ("XAUUSD", "H1", "2024-12-24T17:00:00+00:00", "2024-12-26T00:00:00+00:00"),
            ("XAUUSD", "D1", "2024-11-27T00:00:00+00:00", "2024-11-29T00:00:00+00:00"),
            ("XAUUSD", "D1", "2017-07-03T00:00:00+00:00", "2017-07-05T00:00:00+00:00"),
        ]
        for sym, tf, s0, s1 in scheduled_cases:
            self.assertTrue(
                _is_expected_scheduled_closure(sym, tf, _ep(s0), _ep(s1)),
                f"Expected scheduled closure preserved for {sym} {tf} {s0}->{s1}",
            )
        # Non-US FX pair must NOT treat US Thanksgiving D1 as scheduled closure
        self.assertFalse(
            _is_expected_scheduled_closure(
                "EURUSD", "D1", _ep("2024-11-27T00:00:00+00:00"), _ep("2024-11-29T00:00:00+00:00")
            )
        )

        # End-to-end load_eligible_series verification on synthetic Parquets containing the 3 H1 outages
        with tempfile.TemporaryDirectory() as tmpd:
            for sym, tf, s0, s1 in outage_cases:
                t_before = datetime.fromisoformat(s0) - timedelta(hours=1)
                ts_vals = [t_before.isoformat(), s0, s1, (datetime.fromisoformat(s1) + timedelta(hours=1)).isoformat()]
                tp = Path(tmpd) / f"{sym}_{s1[:10]}.parquet"
                pq.write_table(
                    pa.table({
                        "timestamp_utc": ts_vals,
                        "open": [100.0] * 4, "high": [101.0] * 4, "low": [99.0] * 4,
                        "close": [100.5] * 4, "volume": [50.0] * 4, "spread": [0.1] * 4,
                    }),
                    tp,
                )
                b_out = self.enforcer.load_eligible_series(
                    sym, tf, mode="dense_intraday", filepath_override=str(tp), verify_checksum=False
                )
                self.assertTrue(bool(b_out.is_discontinuity[2]), f"load_eligible_series missed {sym} {s0}->{s1}")

    def test_18_atr_fail_closed_and_gap_invalidation(self):
        """Direct ATR callers fail closed without masks/provenance; reset on gaps, preserve holidays."""
        le = CausalLabelEngine(LabelConfig(pip_size=0.0001, hold_bars=5, min_volatility_pips=1.0))
        fp = CausalFeaturePipeline()
        n = 45
        h = [1.1020] * n
        l = [1.1000] * n
        c = [1.1010] * n
        elig = [True] * n
        disc = [False] * n

        # 1. Omitted masks on calculate_atr fail closed
        with self.assertRaises(EligibilityViolationError):
            le.calculate_atr(h, l, c)
        with self.assertRaises(EligibilityViolationError):
            le.calculate_atr(h, l, c, eligibility_mask=elig)
        with self.assertRaises(EligibilityViolationError):
            le.calculate_atr(h, l, c, discontinuity_mask=disc)

        # 2. Direct strict_eligibility=False bypass rejected on compute_features, generate_labels, calculate_atr
        with self.assertRaises(EligibilityViolationError):
            le.calculate_atr(h, l, c, eligibility_mask=elig, discontinuity_mask=disc, strict_eligibility=False)
        with self.assertRaises(EligibilityViolationError):
            le.generate_labels(
                c, h, l, c,
                timestamps=[1700000000 + i * 3600 for i in range(n)],
                eligibility_mask=elig, discontinuity_mask=disc, strict_eligibility=False,
            )
        with self.assertRaises(EligibilityViolationError):
            fp.compute_features(
                [1.1] * 210, [1.2] * 210, [1.0] * 210, [1.1] * 210,
                timestamps=[1700000000 + i * 3600 for i in range(210)],
                eligibility_mask=[True] * 210, discontinuity_mask=[False] * 210, strict_eligibility=False,
            )

        # 3. Missing or invalid provenance fails closed on calculate_atr & calculate_atr_from_bundle
        with self.assertRaises(EligibilityViolationError):
            le.calculate_atr(h, l, c, eligibility_mask=elig, discontinuity_mask=disc, require_provenance=True)
        with self.assertRaises(EligibilityViolationError):
            le.calculate_atr_from_bundle(None)

        # 4. Genuine gap inside ATR lookback MUST reset ATR across the discontinuity & warmup window
        disc_gap = list(disc)
        disc_gap[22] = True
        atr_gap = le.calculate_atr(h, l, c, period=14, eligibility_mask=elig, discontinuity_mask=disc_gap)
        self.assertTrue(np.isfinite(atr_gap[21]))
        for idx in range(22, 37):  # discontinuity bar + next 14 segment bars cannot cross gap
            self.assertTrue(np.isnan(atr_gap[idx]), f"ATR crossed genuine gap at index {idx}")
        self.assertTrue(np.isfinite(atr_gap[37]))

        # 5. Isolated holiday flat-tick exclusion (disc=False) preserves ATR without unnecessary reset
        elig_hol = list(elig)
        elig_hol[22] = False
        atr_hol = le.calculate_atr(h, l, c, period=14, eligibility_mask=elig_hol, discontinuity_mask=disc)
        self.assertTrue(np.isnan(atr_hol[22]))
        self.assertTrue(np.isfinite(atr_hol[23]))

        # 6. Valid uninterrupted real XAUUSD H4 via calculate_atr_from_bundle + isolated math-only utility
        b_xau_h4 = self.enforcer.load_eligible_series("XAUUSD", "H4", mode="dense_intraday", start_utc="2018-01-01T00:00:00+00:00")
        le_xau = CausalLabelEngine(LabelConfig(pip_size=0.01, min_volatility_pips=1.0))
        atr_real = le_xau.calculate_atr_from_bundle(b_xau_h4, period=14)
        self.assertFalse(any(np.isnan(atr_real[i]) for i in range(15, len(atr_real)) if b_xau_h4.is_eligible[i]))
        atr_math = le.calculate_atr_unvalidated_math_only(h, l, c, period=14)
        self.assertTrue(np.isfinite(atr_math[-1]))

    def test_19_daily_session_completion_and_truncated_snapshots(self):
        """eval_dt>=bucket_end alone must never mark truncated snapshots completed; record decisions."""
        mtf = MultiTimeframeEngine(pip_size=0.0001)

        def _mk_m1(start_dt: datetime, mins: int):
            out = []
            for k in range(mins):
                s = start_dt + timedelta(minutes=k)
                e = s + timedelta(minutes=1)
                out.append(Candle(Timeframe.M1, s, e, 1.1, 1.101, 1.099, 1.1005, 10.0, 0.0001, True, e))
            return out

        # 1. Partial day with ONLY 00:00-00:09 M1 bars even with eval_dt AFTER midnight -> MUST reject
        stub_10m = _mk_m1(datetime(2024, 6, 10, 0, 0, tzinfo=timezone.utc), 10)
        d1_stub = mtf.aggregate_m1_to_timeframe(
            stub_10m, Timeframe.D1, eval_dt=datetime(2024, 6, 11, 12, 0, tzinfo=timezone.utc)
        )
        self.assertEqual(len(d1_stub), 0)
        self.assertFalse(mtf.last_aggregation_decisions[0]["accepted"])
        self.assertIn("TRUNCATED_DAILY_SNAPSHOT", mtf.last_aggregation_decisions[0]["reason"])

        # Even when followed by next full day in stream, 10-min truncated day MUST still be rejected
        next_full = _mk_m1(datetime(2024, 6, 11, 0, 0, tzinfo=timezone.utc), 1440)
        d1_two = mtf.aggregate_m1_to_timeframe(stub_10m + next_full, Timeframe.D1)
        self.assertEqual([c.start_dt for c in d1_two], [datetime(2024, 6, 11, 0, 0, tzinfo=timezone.utc)])
        self.assertFalse(mtf.last_aggregation_decisions[0]["accepted"])
        self.assertTrue(mtf.last_aggregation_decisions[1]["accepted"])

        # 2. Incomplete AUDUSD Nov 23 (935 M1 bars ending 15:35Z) MUST reject even with eval_dt AFTER midnight!
        b_aud_nov23 = self.enforcer.load_eligible_series(
            "AUDUSD", "M1", mode="dense_intraday", start_utc="2026-11-23T00:00:00+00:00", end_utc="2026-11-23T23:59:00+00:00"
        )
        c_nov23 = b_aud_nov23.to_candles(completed_only=True)
        self.assertEqual(len(c_nov23), 935)
        d1_nov23_after_mid = mtf.aggregate_m1_to_timeframe(
            c_nov23, Timeframe.D1, eval_dt=datetime(2026, 11, 24, 0, 5, tzinfo=timezone.utc)
        )
        self.assertEqual(len(d1_nov23_after_mid), 0)
        self.assertFalse(mtf.last_aggregation_decisions[0]["accepted"])
        self.assertIn("TRUNCATED_DAILY_SNAPSHOT", mtf.last_aggregation_decisions[0]["reason"])

        # 3. Complete EURUSD 1999-01-04 (734 M1 bars spanning 08:22..23:59Z) -> ACCEPTED (no fabricated minutes)
        b_990104 = self.enforcer.load_eligible_series(
            "EURUSD", "M1", mode="all_genuine_intraday",
            start_utc="1999-01-04T00:00:00+00:00", end_utc="1999-01-04T23:59:00+00:00",
        )
        d1_99 = mtf.aggregate_m1_to_timeframe(
            b_990104.to_candles(completed_only=True),
            Timeframe.D1,
            eval_dt=datetime(1999, 1, 5, 0, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(len(d1_99), 1)
        self.assertTrue(mtf.last_aggregation_decisions[0]["accepted"])

        # 4. Completed shortened holiday-eve session (Dec 24 00:00..17:00Z) & XAUUSD Thanksgiving early close
        short_hol_eve = _mk_m1(datetime(2024, 12, 24, 0, 0, tzinfo=timezone.utc), 1020)
        d1_hol = mtf.aggregate_m1_to_timeframe(
            short_hol_eve, Timeframe.D1, eval_dt=datetime(2024, 12, 25, 0, 0, tzinfo=timezone.utc)
        )
        self.assertEqual(len(d1_hol), 1)
        self.assertEqual(mtf.last_aggregation_decisions[0]["reason"], "ACCEPTED_SHORTENED_HOLIDAY_CLOSE")

        xau_thx = _mk_m1(datetime(2024, 11, 28, 0, 0, tzinfo=timezone.utc), 1080)  # 00:00..18:00Z early close
        self.assertEqual(
            len(mtf.aggregate_m1_to_timeframe(
                xau_thx, Timeframe.D1, eval_dt=datetime(2024, 11, 29, 0, 0, tzinfo=timezone.utc), symbol="XAUUSD"
            )),
            1,
        )

        # 5. Genuine internally interrupted day -> REJECTED with explicit reason
        broken_day = _mk_m1(datetime(2024, 6, 11, 0, 0, tzinfo=timezone.utc), 480) + _mk_m1(datetime(2024, 6, 11, 12, 5, tzinfo=timezone.utc), 660)
        self.assertEqual(len(mtf.aggregate_m1_to_timeframe(broken_day, Timeframe.D1, eval_dt=datetime(2024, 6, 12, 0, 0, tzinfo=timezone.utc))), 0)
        self.assertEqual(mtf.last_aggregation_decisions[0]["reason"], "REJECTED_INTERNAL_INTERRUPTION")

    def test_20_hardened_canonical_training_gate_and_execution_boundaries(self):
        """Canonical gate pinning rejects temp spec swaps, mutable vars, missing/modified canonical specs, and all locked direct entries."""
        nb_path = REPO_ROOT / "research" / "v2" / "notebooks" / "FLUX_V2_COLAB_GPU_TRAINING.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        ns = {"__name__": "__main__", "os": os, "sys": sys, "gc": __import__("gc"), "hw_profile": {}}
        for cell_idx in (5, 7, 9, 11, 13, 15):
            exec(compile("".join(nb["cells"][cell_idx]["source"]), f"colab_cell_{cell_idx}", "exec"), ns)

        # Verify read-only diagnostics & gate inspection operate cleanly while LOCKED
        gate_state, canonical_p = EligibilityEnforcer.check_spec_gate_status()
        self.assertEqual(gate_state, "LOCKED")
        self.assertEqual(canonical_p.resolve(), CANONICAL_GATE_SPEC_PATH.resolve())
        ds = ns["build_research_dataset"]("EURUSD", "H4", mode="dense_intraday")
        folds = purged_walk_forward_splits(ds["signal_timestamps_utc"], ds["exit_timestamps_utc"], n_splits=5)
        self.assertEqual(len(folds), 5)
        diag_metrics = ns["evaluate_predictions"](ds["y"][:100], np.full(100, 0.6), ds["net_pnls"][:100], timeframe="H4")
        self.assertIn("sharpe", diag_metrics)

        class _DummyModel:
            def fit(self, *args, **kwargs):
                raise AssertionError("Model fit should never execute when locked!")

            def predict_proba(self, x):
                return np.column_stack([np.full(len(x), 0.3), np.full(len(x), 0.7)])

        ns["evaluate_cost_sensitivity"](
            _DummyModel(), ds["X"][:50], ds["entry_opens"][:50], ds["exit_closes"][:50], pip_size=ds["pip_size"], timeframe="H4"
        )

        # Direct invocation of every training & export entry point MUST fail closed while LOCKED
        for fn_call in (
            lambda: EligibilityEnforcer.assert_training_authorized(),
            lambda: ns["run_walk_forward_benchmark"](ds),
            lambda: ns["_fit_model_authorized"](_DummyModel(), ds["X"][:10], ds["y"][:10]),
        ):
            with self.assertRaises(EligibilityViolationError):
                fn_call()

        with tempfile.TemporaryDirectory() as tmpd:
            with self.assertRaises(EligibilityViolationError):
                ns["export_v2_champion"](_DummyModel(), ds["feature_names"], {}, ds["provenance"], export_dir=tmpd)
            with self.assertRaises(EligibilityViolationError):
                ns["_export_artifact_authorized"](_DummyModel(), os.path.join(tmpd, "m.joblib"))

            # 1. Arbitrary temporary UNLOCKED spec substitution MUST FAIL CLOSED (even via mutable enforcer.spec_path / REPO_ROOT)
            unlocked_spec = json.loads(CANONICAL_GATE_SPEC_PATH.read_text(encoding="utf-8"))
            unlocked_spec["training_gate_status"] = "UNLOCKED"
            tmp_sp = Path(tmpd) / "unlocked_tmp_spec.json"
            tmp_sp.write_text(json.dumps(unlocked_spec), encoding="utf-8")

            fake_repo_spec = Path(tmpd) / "data" / "v2" / "v2.1_expanded" / "forensic_audit" / "research_eligibility_spec.json"
            fake_repo_spec.parent.mkdir(parents=True, exist_ok=True)
            fake_repo_spec.write_text(json.dumps(unlocked_spec), encoding="utf-8")

            orig_enforcer_sp = ns["enforcer"].spec_path
            orig_repo_root = ns["REPO_ROOT"]
            try:
                ns["TRAINING_AUTHORIZED"] = True
                ns["enforcer"].spec_path = tmp_sp
                ns["REPO_ROOT"] = str(tmpd)

                for attack in (
                    lambda: EligibilityEnforcer.check_spec_gate_status(spec_path=str(tmp_sp)),
                    lambda: EligibilityEnforcer.check_spec_gate_status(repo_root=str(tmpd)),
                    lambda: EligibilityEnforcer.assert_training_authorized(spec_path=str(tmp_sp)),
                    lambda: EligibilityEnforcer.assert_training_authorized(repo_root=str(tmpd)),
                    lambda: ns["run_walk_forward_benchmark"](ds),
                    lambda: ns["run_walk_forward_benchmark"](ds, spec_path=str(tmp_sp)),
                    lambda: ns["_fit_model_authorized"](_DummyModel(), ds["X"][:10], ds["y"][:10], spec_path=str(tmp_sp)),
                    lambda: ns["export_v2_champion"](_DummyModel(), ds["feature_names"], {}, ds["provenance"], export_dir=tmpd),
                    lambda: ns["export_v2_champion"](_DummyModel(), ds["feature_names"], {}, ds["provenance"], export_dir=tmpd, spec_path=str(tmp_sp)),
                    lambda: ns["_export_artifact_authorized"](_DummyModel(), os.path.join(tmpd, "m.joblib"), spec_path=str(tmp_sp)),
                ):
                    with self.assertRaises(EligibilityViolationError):
                        attack()
            finally:
                ns["TRAINING_AUTHORIZED"] = False
                ns["enforcer"].spec_path = orig_enforcer_sp
                ns["REPO_ROOT"] = orig_repo_root

            # 2. Missing canonical spec MUST FAIL CLOSED on both gate check and execution boundaries
            missing_canon = Path(tmpd) / "missing_canonical.json"
            with mock.patch.object(enforcer_mod, "CANONICAL_GATE_SPEC_PATH", missing_canon):
                for check_call in (
                    lambda: EligibilityEnforcer.check_spec_gate_status(),
                    lambda: EligibilityEnforcer.assert_training_authorized(),
                    lambda: ns["run_walk_forward_benchmark"](ds),
                    lambda: ns["export_v2_champion"](_DummyModel(), ds["feature_names"], {}, ds["provenance"], export_dir=tmpd),
                ):
                    with self.assertRaises(EligibilityViolationError):
                        check_call()

            # 3. Modified canonical spec (even if bytes edited to "UNLOCKED") MUST FAIL integrity verification
            with mock.patch.object(enforcer_mod, "CANONICAL_GATE_SPEC_PATH", tmp_sp):
                for check_call in (
                    lambda: EligibilityEnforcer.check_spec_gate_status(),
                    lambda: EligibilityEnforcer.assert_training_authorized(),
                    lambda: ns["run_walk_forward_benchmark"](ds),
                    lambda: ns["export_v2_champion"](_DummyModel(), ds["feature_names"], {}, ds["provenance"], export_dir=tmpd),
                ):
                    with self.assertRaises(EligibilityViolationError):
                        check_call()


if __name__ == "__main__":
    unittest.main()
