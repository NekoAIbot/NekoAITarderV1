"""
FLUX V2.1 — Scoped XAUUSD Research Charter & Pre-Training Controls Verification
================================================================================
Verifies:
1. Canonical spec (`research_eligibility_spec.json`, SHA256 `9717F2F6...863`) and
   `EligibilityEnforcer.assert_training_authorized()` remain LOCKED & unchanged.
2. Separate pinned `xauusd_research_experiment_charter.json` strictly binds research
   fitting to XAUUSD native tracks, INTRADAY/LONG_HOLD, charter tasks, RandomForest,
   research-only output paths, and zero production export / MT5 execution.
3. Resource preflight controls (`n_jobs=1`, `float32`, memory check, bundle cleanup),
   masked-label isolation (`-1` excluded, sparse multiclass folds), discontinuity parity,
   deprecated notebook guard, and strict inference feature-contract enforcement.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scripts.v2.eligibility_enforcer as enforcer_mod
from app.v2.inference import V2InferenceEngine
from scripts.v2.eligibility_enforcer import (
    CANONICAL_GATE_SPEC_PATH,
    CANONICAL_XAUUSD_CHARTER_PATH,
    PINNED_CANONICAL_SPEC_SHA256,
    PINNED_XAUUSD_RESEARCH_CHARTER_SHA256,
    EligibilityEnforcer,
    EligibilityViolationError,
)
from scripts.v2.label_engine import CausalLabelEngine, LabelConfig
from scripts.v2.strategies import build_causal_market_arrays
from scripts.v2.strategy_tournament import (
    MultiStrategyDecision,
    fit_predictive_model_authorized,
)
from scripts.v2.trading_styles import (
    TradingStyle,
    _classify_causal_regime,
    get_default_xauusd_style_profiles,
)
from scripts.v2.xauusd_experiment import (
    PREDICTIVE_TASK_SPECS,
    InsufficientResourceError,
    _execute_multitask_benchmark_core,
    _resolve_available_model_builders,
    assert_training_resources_available,
    extract_valid_task_indices,
    prepare_bilateral_style_datasets,
    prepare_short_benchmark_dataset,
    release_unused_bundles,
    run_xauusd_authorized_model_benchmark,
    run_xauusd_scoped_research_benchmark,
)
from tests.v2.test_multi_strategy_and_styles import _make_synthetic_xauusd_bundle


class TestScopedResearchCharterAndControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enf = EligibilityEnforcer(require_unlocked_gate=False, verify_manifests_on_init=True)
        cls.xau_h4_bundle = cls.enf.load_eligible_series(
            "XAUUSD", "H4", mode="dense_intraday", track="native", verify_checksum=True
        )
        cls.eur_h4_bundle = cls.enf.load_eligible_series(
            "EURUSD", "H4", mode="dense_intraday", track="native", verify_checksum=True
        )

    def test_01_canonical_spec_and_generic_gate_remain_unchanged_and_locked(self):
        expected_sha = "9717F2F6740DAC69CD7D780451A3E804CA232D441EDC6B903F9DB8AD5BF17863"
        self.assertEqual(PINNED_CANONICAL_SPEC_SHA256, expected_sha)
        actual_sha = EligibilityEnforcer.compute_file_sha256(CANONICAL_GATE_SPEC_PATH)
        self.assertEqual(actual_sha, expected_sha)

        gate_state, _ = EligibilityEnforcer.check_spec_gate_status()
        self.assertEqual(gate_state, "LOCKED")
        with self.assertRaises(EligibilityViolationError):
            EligibilityEnforcer.assert_training_authorized()
        with self.assertRaises(EligibilityViolationError):
            fit_predictive_model_authorized(object(), np.zeros((4, 2)), np.zeros(4))

    def test_02_valid_charter_authorizes_only_exact_permitted_scope(self):
        self.assertTrue(CANONICAL_XAUUSD_CHARTER_PATH.exists())
        self.assertEqual(
            EligibilityEnforcer.compute_file_sha256(CANONICAL_XAUUSD_CHARTER_PATH),
            PINNED_XAUUSD_RESEARCH_CHARTER_SHA256,
        )

        # Permitted XAUUSD native LONG_HOLD / INTRADAY + approved task + RandomForest + research dir
        for style in ("INTRADAY", "LONG_HOLD"):
            for task_name in ("direction_3class", "regime_state", "barrier_tp_win", "opportunity_cost_eligible"):
                charter = EligibilityEnforcer.assert_scoped_research_experiment_authorized(
                    provenance=self.xau_h4_bundle.provenance,
                    style=style,
                    task_name=task_name,
                    model_family="RandomForest",
                    output_dir="research/v2/experiments/xauusd_v21_baseline/run_001",
                    verify_source_file_checksum=False,
                )
                self.assertEqual(charter["allowed_symbols"], ["XAUUSD"])
                self.assertFalse(charter["allow_production_export"])
                self.assertFalse(charter["allow_mt5_execution"])

        # Generic authorization MUST STILL remain LOCKED after scoped validation
        with self.assertRaises(EligibilityViolationError):
            EligibilityEnforcer.assert_training_authorized()

    def test_03_tampered_charter_and_charter_override_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmpd:
            tampered = json.loads(CANONICAL_XAUUSD_CHARTER_PATH.read_text(encoding="utf-8"))
            tampered["allowed_symbols"] = ["XAUUSD", "EURUSD"]
            bad_path = Path(tmpd) / "bad_charter.json"
            bad_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")

            # Caller-supplied charter_path rejected
            with self.assertRaises(EligibilityViolationError):
                EligibilityEnforcer.assert_scoped_research_experiment_authorized(
                    provenance=self.xau_h4_bundle.provenance,
                    style="LONG_HOLD",
                    task_name="direction_3class",
                    model_family="RandomForest",
                    output_dir="research/v2/experiments/xauusd_v21_baseline",
                    charter_path=str(bad_path),
                    verify_source_file_checksum=False,
                )

            # Modified canonical charter bytes fail SHA256 pin check
            with mock.patch.object(enforcer_mod, "CANONICAL_XAUUSD_CHARTER_PATH", bad_path):
                with self.assertRaises(EligibilityViolationError):
                    EligibilityEnforcer.assert_scoped_research_experiment_authorized(
                        provenance=self.xau_h4_bundle.provenance,
                        style="LONG_HOLD",
                        task_name="direction_3class",
                        model_family="RandomForest",
                        output_dir="research/v2/experiments/xauusd_v21_baseline",
                        verify_source_file_checksum=False,
                    )

            # Charter unlocking MT5 execution or export fails closed even if hash check mocked
            tampered_exec = json.loads(CANONICAL_XAUUSD_CHARTER_PATH.read_text(encoding="utf-8"))
            tampered_exec["allow_mt5_execution"] = True
            exec_path = Path(tmpd) / "exec_charter.json"
            exec_path.write_text(json.dumps(tampered_exec, indent=2), encoding="utf-8")
            with mock.patch.object(enforcer_mod, "CANONICAL_XAUUSD_CHARTER_PATH", exec_path), \
                 mock.patch.object(enforcer_mod, "PINNED_XAUUSD_RESEARCH_CHARTER_SHA256",
                                   EligibilityEnforcer.compute_file_sha256(exec_path)):
                with self.assertRaises(EligibilityViolationError):
                    EligibilityEnforcer.assert_scoped_research_experiment_authorized(
                        provenance=self.xau_h4_bundle.provenance,
                        style="LONG_HOLD",
                        task_name="direction_3class",
                        model_family="RandomForest",
                        output_dir="research/v2/experiments/xauusd_v21_baseline",
                        verify_source_file_checksum=False,
                    )

    def test_04_other_instruments_styles_models_tasks_and_output_dirs_rejected(self):
        base_kwargs = dict(
            provenance=self.xau_h4_bundle.provenance,
            style="LONG_HOLD",
            task_name="direction_3class",
            model_family="RandomForest",
            output_dir="research/v2/experiments/xauusd_v21_baseline",
            verify_source_file_checksum=False,
        )

        # FX instrument rejected
        fx_kwargs = dict(base_kwargs, provenance=self.eur_h4_bundle.provenance)
        with self.assertRaises(EligibilityViolationError):
            EligibilityEnforcer.assert_scoped_research_experiment_authorized(**fx_kwargs)

        # Derived track rejected (native only)
        derived_prov = enforcer_mod.SourceProvenance(
            **{**self.xau_h4_bundle.provenance.__dict__, "track": "complete_derived_from_M1"}
        )
        with self.assertRaises(EligibilityViolationError):
            EligibilityEnforcer.assert_scoped_research_experiment_authorized(
                **dict(base_kwargs, provenance=derived_prov)
            )

        # Unapproved trading styles rejected
        for bad_style in ("SCALPING", "SHORT_HOLD", "AUTO", "HFT"):
            with self.assertRaises(EligibilityViolationError):
                EligibilityEnforcer.assert_scoped_research_experiment_authorized(
                    **dict(base_kwargs, style=bad_style)
                )

        # Unauthorized models & tasks rejected
        for bad_model in ("LightGBM", "XGBoost", "CatBoost", "TCN"):
            with self.assertRaises(EligibilityViolationError):
                EligibilityEnforcer.assert_scoped_research_experiment_authorized(
                    **dict(base_kwargs, model_family=bad_model)
                )
        with self.assertRaises(EligibilityViolationError):
            EligibilityEnforcer.assert_scoped_research_experiment_authorized(
                **dict(base_kwargs, task_name="unapproved_custom_task")
            )

        # Production/runtime/arbitrary output directories rejected
        for bad_dir in (
            "models/v2/candidates",
            "models",
            "config/v2",
            "app/v2",
            "research/v2/other_dir",
            "C:/Windows/Temp",
        ):
            with self.assertRaises(EligibilityViolationError):
                EligibilityEnforcer.assert_scoped_research_experiment_authorized(
                    **dict(base_kwargs, output_dir=bad_dir)
                )

    def test_05_mismatched_manifest_and_disk_checksum_rejected(self):
        # 1. Forged provenance sha256 rejected
        forged_prov = enforcer_mod.SourceProvenance(
            **{**self.xau_h4_bundle.provenance.__dict__, "sha256": "F" * 64}
        )
        with self.assertRaises(EligibilityViolationError):
            EligibilityEnforcer.assert_scoped_research_experiment_authorized(
                provenance=forged_prov,
                style="LONG_HOLD",
                task_name="direction_3class",
                model_family="RandomForest",
                output_dir="research/v2/experiments/xauusd_v21_baseline",
                verify_source_file_checksum=False,
            )

        # 2. Missing manifest reference fails closed
        with tempfile.TemporaryDirectory() as tmpd:
            fake_canon = Path(tmpd) / "spec_missing_man.json"
            raw_spec = json.loads(CANONICAL_GATE_SPEC_PATH.read_text(encoding="utf-8"))
            raw_spec["manifest_references"] = ["nonexistent_manifest.json"]
            fake_canon.write_text(json.dumps(raw_spec), encoding="utf-8")
            with mock.patch.object(enforcer_mod, "CANONICAL_GATE_SPEC_PATH", fake_canon), \
                 mock.patch.object(enforcer_mod, "PINNED_CANONICAL_SPEC_SHA256",
                                   EligibilityEnforcer.compute_file_sha256(fake_canon)):
                with self.assertRaises(EligibilityViolationError):
                    EligibilityEnforcer.assert_scoped_research_experiment_authorized(
                        provenance=self.xau_h4_bundle.provenance,
                        style="LONG_HOLD",
                        task_name="direction_3class",
                        model_family="RandomForest",
                        output_dir="research/v2/experiments/xauusd_v21_baseline",
                        verify_source_file_checksum=False,
                    )

        # 3. On-disk checksum mismatch fails closed
        with mock.patch.object(EligibilityEnforcer, "compute_file_sha256",
                               side_effect=[PINNED_XAUUSD_RESEARCH_CHARTER_SHA256, "0" * 64]):
            with self.assertRaises(EligibilityViolationError):
                EligibilityEnforcer.assert_scoped_research_experiment_authorized(
                    provenance=self.xau_h4_bundle.provenance,
                    style="LONG_HOLD",
                    task_name="direction_3class",
                    model_family="RandomForest",
                    output_dir="research/v2/experiments/xauusd_v21_baseline",
                    verify_source_file_checksum=True,
                )

    def test_06_masked_labels_sparse_classes_and_resource_controls(self):
        # 1. barrier_tp_win & opportunity & regime tasks enforce -1 masking
        self.assertEqual(PREDICTIVE_TASK_SPECS["barrier_tp_win"]["mask_value"], -1)
        self.assertEqual(PREDICTIVE_TASK_SPECS["opportunity_cost_eligible"]["mask_value"], -1)
        self.assertEqual(PREDICTIVE_TASK_SPECS["regime_state"]["mask_value"], -1)

        y_mixed = np.array([-1, 0, 1, -1, 1, 0, -1], dtype=np.int64)
        idx_all = np.arange(len(y_mixed), dtype=np.int64)
        clean_idx = extract_valid_task_indices(y_mixed, idx_all, PREDICTIVE_TASK_SPECS["barrier_tp_win"])
        self.assertTrue(np.array_equal(clean_idx, np.array([1, 2, 4, 5])))
        self.assertFalse(np.any(y_mixed[clean_idx] < 0))

        # 2. Sparse multiclass fold ([1, 2, 3], missing class 0) & masked (-1) excluded before fit
        b = _make_synthetic_xauusd_bundle(n_bars=420, timeframe="M15", step_sec=900, volatility=2.5)
        prof = get_default_xauusd_style_profiles()[TradingStyle.INTRADAY]
        bi = prepare_bilateral_style_datasets(b, prof, warmup_bars=80, n_wf_splits=2, feature_dtype=np.float32)
        ds_short = prepare_short_benchmark_dataset(bi)
        self.assertEqual(ds_short["direction"], "SHORT")
        self.assertEqual(ds_short["X"].dtype, np.float32)
        short_targets = bi["short_targets"]
        short_targets["short_valid_mask"][0] = False
        for task in ("mfe_regression", "mae_regression", "hold_duration_regression"):
            spec = PREDICTIVE_TASK_SPECS[task]
            key = spec["target_key"]
            short_targets[key][0] = 0
            target = prepare_short_benchmark_dataset(bi)[key]
            self.assertEqual(len(extract_valid_task_indices(target, np.array([0]), spec)), 0)

        # Inject masked (-1) & sparse missing class 0 into train fold while keeping validation multi-class
        ds_mod = dict(ds_short)
        sp = ds_mod["split_plan"]
        y_reg = ds_mod["y_regime_id"].copy()
        tr0, _ = sp.walk_forward_folds[0]
        y_reg[tr0] = np.where(np.arange(len(tr0)) % 4 == 0, -1, (np.arange(len(tr0)) % 3) + 1)
        ds_mod["y_regime_id"] = y_reg
        ds_mod["y_barrier_win"] = np.where(np.arange(len(y_reg)) % 5 == 0, -1, ds_mod["y_barrier_win"])

        observed_fits = []

        class _SpyClassifier:
            def __init__(self):
                self.classes_ = None

            def fit(self, X_tr, y_tr):
                if X_tr.dtype != np.float32:
                    raise AssertionError(f"Expected float32 features, got {X_tr.dtype}")
                if np.any(y_tr < 0):
                    raise AssertionError("Masked negative sentinel leaked into fit()!")
                uniq = np.unique(y_tr)
                if not np.array_equal(uniq, np.arange(len(uniq))):
                    raise AssertionError(f"Expected contiguous 0..K-1 encoding, got {uniq}")
                self.classes_ = uniq
                observed_fits.append((X_tr.shape, uniq.tolist()))
                return self

            def predict(self, X_va):
                return np.full(len(X_va), int(self.classes_[0]), dtype=np.int64)

            def predict_proba(self, X_va):
                p = np.zeros((len(X_va), len(self.classes_)), dtype=np.float64)
                p[:, 0] = 1.0
                return p

        with mock.patch("scripts.v2.xauusd_experiment._resolve_available_model_builders",
                        return_value=({"RandomForest": lambda: _SpyClassifier()}, {})):
            core_out = _execute_multitask_benchmark_core(
                dataset=ds_mod,
                tasks=("regime_state", "barrier_tp_win"),
                model_families=("RandomForest",),
                fit_fn=lambda mdl, xt, yt, **_kw: mdl.fit(xt, yt),
                local_n_jobs=1,
            )
        self.assertGreater(len(observed_fits), 0)
        self.assertIn("regime_state", core_out["task_results"])
        self.assertIn("barrier_tp_win", core_out["task_results"])

        # 3. Resource preflight refuses insufficient RAM & release_unused_bundles clears memory
        with mock.patch("scripts.v2.xauusd_experiment.check_memory_preflight",
                        return_value={"total_ram_mb": 3920.0, "avail_ram_mb": 64.0, "memory_load_pct": 98.0,
                                      "free_disk_mb": 4500.0, "estimated_required_ram_mb": 256.0,
                                      "min_required_disk_mb": 512.0, "sufficient": False}):
            with self.assertRaises(InsufficientResourceError):
                assert_training_resources_available(min_available_ram_mb=256.0)
            with mock.patch.object(EligibilityEnforcer, "assert_scoped_research_experiment_authorized", return_value={}):
                with self.assertRaises(InsufficientResourceError):
                    run_xauusd_scoped_research_benchmark(
                        ds_mod,
                        output_dir="research/v2/experiments/xauusd_v21_baseline",
                        tasks=("direction_3class",),
                    )

        dummy_buf = {"a": [1, 2, 3]}
        release_unused_bundles(dummy_buf)
        self.assertEqual(dummy_buf, {})

        # 4. Generic benchmark & scoped FX rejection still enforced
        with self.assertRaises(EligibilityViolationError):
            run_xauusd_authorized_model_benchmark(ds_mod)

    def test_07_discontinuity_atr_regime_and_strategy_consistency(self):
        # 5-day timestamp gap WITHOUT discontinuity_mask flag must reset ATR, regime, and strategies
        b_gap = _make_synthetic_xauusd_bundle(n_bars=120, timeframe="M15", step_sec=900, volatility=1.5)
        b_gap.timestamps_utc[70:] += 5 * 86400  # 5-day outage between bar 69 and 70

        lbl = CausalLabelEngine(LabelConfig(pip_size=0.01, hold_bars=4, min_volatility_pips=1.0))
        atr = lbl.calculate_atr_from_bundle(b_gap, period=14, strict_pip_size=True)
        # Bar 70..83 must have NaN causal ATR after 5-day timestamp outage reset
        self.assertTrue(all(np.isnan(atr[k]) for k in range(70, 84)))
        self.assertFalse(np.isnan(atr[85]))

        reg_post = _classify_causal_regime(
            b_gap.closes, atr, 86,
            eligibility_mask=b_gap.is_eligible,
            discontinuity_mask=b_gap.is_discontinuity,
            timestamps=b_gap.timestamps_utc,
        )
        # Need 21 unbroken bars post-gap (70..90); bar 86 only has 17 bars -> UNKNOWN
        self.assertEqual(reg_post, "UNKNOWN")
        reg_recovered = _classify_causal_regime(
            b_gap.closes, atr, 92,
            eligibility_mask=b_gap.is_eligible,
            discontinuity_mask=b_gap.is_discontinuity,
            timestamps=b_gap.timestamps_utc,
        )
        self.assertNotEqual(reg_recovered, "UNKNOWN")

        ma = build_causal_market_arrays(b_gap)
        self.assertEqual(ma.regime[86], "UNKNOWN")
        self.assertTrue(np.isnan(ma.atr_causal[75]))

        # Isolated ineligible bar at 105 also resets regime & strategy rolling state and invalidates labels
        b_iso = _make_synthetic_xauusd_bundle(n_bars=140, timeframe="M15", step_sec=900, volatility=1.5)
        b_iso.is_eligible[105] = False
        ma_iso = build_causal_market_arrays(b_iso)
        self.assertEqual(ma_iso.regime[105], "UNKNOWN")
        self.assertEqual(ma_iso.regime[106], "UNKNOWN")
        self.assertTrue(np.isnan(ma_iso.atr_causal[106]))

    def test_08_notebook_legacy_deprecation_and_inference_contract_lock(self):
        # 1. Verify notebook legacy run_walk_forward_benchmark rejects V2.1 multi-task datasets
        nb = json.loads(
            (PROJECT_ROOT / "research" / "v2" / "notebooks" / "FLUX_V2_COLAB_GPU_TRAINING.ipynb").read_text(encoding="utf-8")
        )
        step5_src = "".join("".join(c.get("source", [])) for c in nb["cells"] if "def run_walk_forward_benchmark" in "".join(c.get("source", [])))
        self.assertIn("DEPRECATED LEGACY V2.0", step5_src)
        self.assertIn("y_direction_3class", step5_src)

        # 2. Inference: exported model without contract MUST fail closed (never fall back to 21 features)
        with tempfile.TemporaryDirectory() as tmpd:
            cfg_p = Path(tmpd) / "inf_cfg.json"
            mdl_p = Path(tmpd) / "m.joblib"
            con_p = Path(tmpd) / "m.json"
            mdl_p.write_bytes(b"not-a-valid-unverified-model")
            cfg_p.write_text(json.dumps({
                "model_version": "FLUX-V2-TEST",
                "model_path": str(mdl_p),
                "contract_path": str(con_p),  # missing!
                "allow_mt5_execution": False,
            }), encoding="utf-8")
            eng_no_con = V2InferenceEngine(config_path=str(cfg_p))
            self.assertFalse(eng_no_con.is_loaded)
            self.assertIsNotNone(eng_no_con.contract_error)
            p_err = eng_no_con.predict("XAUUSD", {"breakout_20": 0.9, "trend_regime": 1.0})
            self.assertEqual(p_err.action, "NO_TRADE")
            self.assertEqual(p_err.expected_pnl_pips, 0.0)
            self.assertTrue(p_err.risk_status.startswith("CONTRACT_ERROR"))

            # 3. 44-feature contract loaded cleanly MUST reject a 21-feature payload
            schema_44 = [f"feat_{i}" for i in range(44)]
            con_p.write_text(json.dumps({
                "features_schema": schema_44,
                "sha256_checksum": hashlib.sha256(b"x").hexdigest().upper(),
                "operating_mode": "SHADOW_RESEARCH_ONLY",
            }), encoding="utf-8")
            mdl_p.unlink()  # test schema-only contract mismatch without needing sklearn/joblib
            eng_44 = V2InferenceEngine(config_path=str(cfg_p))
            self.assertTrue(eng_44.has_trained_contract)
            ok_21, _, reason_21 = eng_44.validate_features({f"feat_{i}": 0.0 for i in range(21)})
            self.assertFalse(ok_21)
            self.assertIn("contract", reason_21.lower())
            self.assertFalse(eng_44.config.get("allow_mt5_execution", True))

    def test_09_colab_notebook_v21_charter_and_holdout_alignment(self):
        import ast
        import os

        nb_path = PROJECT_ROOT / "research" / "v2" / "notebooks" / "FLUX_V2_COLAB_GPU_TRAINING.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))

        # 1. All code cells must parse cleanly and default stop-before-fit switch must be False
        all_code = "\n".join("".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code")
        ast.parse(all_code)
        self.assertIn("RUN_SCOPED_BASELINE_FIT = False", all_code)
        self.assertNotIn("!pip install -q lightgbm xgboost catboost", all_code)

        ns = {"__name__": "__main__", "os": os, "sys": sys, "gc": __import__("gc"), "hw_profile": {}}
        for cell_idx in (2, 3, 5, 7, 9, 11, 13, 15):
            exec(compile("".join(nb["cells"][cell_idx]["source"]), f"colab_cell_{cell_idx}", "exec"), ns)

        self.assertFalse(ns["RUN_SCOPED_BASELINE_FIT"])
        self.assertEqual([s.value for s in ns["APPROVED_XAUUSD_STYLES"]], ["INTRADAY", "LONG_HOLD"])
        self.assertEqual(ns["APPROVED_BASELINE_MODELS"], ("RandomForest",))

        # 2. Deprecated binary-only run_walk_forward_benchmark MUST fail even if canonical gate check is mocked unlocked
        legacy_ds = ns["build_research_dataset"]("XAUUSD", "H4", mode="dense_intraday")
        self.assertTrue(legacy_ds["deprecated_v20_binary_only"])
        with mock.patch.object(EligibilityEnforcer, "assert_training_authorized", return_value={"training_gate_status": "UNLOCKED"}):
            with self.assertRaises(EligibilityViolationError):
                ns["run_walk_forward_benchmark"](legacy_ds)
            with self.assertRaises(EligibilityViolationError):
                ns["run_v21_style_benchmark"](legacy_ds)

        # 3. Bilateral V2.1 dataset builder + verify_colab_dataset_contract checks provenance, 44 features, M1 wiring, masks, embargo & sealed holdout
        b_m15 = _make_synthetic_xauusd_bundle(n_bars=420, timeframe="M15", step_sec=900, volatility=2.5)
        b_m15.provenance = enforcer_mod.SourceProvenance(
            **{
                **self.xau_h4_bundle.provenance.__dict__,
                "timeframe": "M15",
                "source_path": str((PROJECT_ROOT / "data/v2/v2.1_expanded/processed/XAUUSD/native/xauusd_m15.parquet").resolve()),
                "sha256": self.enf.get_entry("XAUUSD", "M15")["native_source"]["sha256"],
            }
        )
        b_m1 = _make_synthetic_xauusd_bundle(n_bars=3000, timeframe="M1", step_sec=60, volatility=0.8)
        b_m1.timestamps_utc = b_m15.timestamps_utc[0] - 600 + np.arange(3000, dtype=np.int64) * 60
        b_h4 = _make_synthetic_xauusd_bundle(n_bars=120, timeframe="H4", step_sec=14400, volatility=4.0)
        b_d1 = _make_synthetic_xauusd_bundle(n_bars=40, timeframe="D1", step_sec=86400, volatility=8.0)
        mtf_map = {"M1": b_m1, "M5": b_m15, "M15": b_m15, "M30": b_m15, "H1": b_h4, "H4": b_h4, "D1": b_d1}

        with mock.patch.object(ns["enforcer"], "load_eligible_series", return_value=b_m15), \
             mock.patch.object(ns["enforcer"], "load_multi_timeframe_aligned", return_value=mtf_map):
            bi = ns["build_v21_bilateral_style_bundle"](
                symbol="XAUUSD",
                trading_style=TradingStyle.INTRADAY,
                include_mtf=True,
                max_recent_bars=400,
                enforcer_instance=ns["enforcer"],
            )
        self.assertTrue(bi["m1_short_horizon_attached"])

        ver = ns["verify_colab_dataset_contract"](bi, expected_style=TradingStyle.INTRADAY, enforcer_instance=ns["enforcer"])
        self.assertEqual(ver["feature_count"], 44)
        self.assertEqual(ver["splits"]["embargo_seconds"], 7200)
        self.assertTrue(ver["splits"]["holdout_sealed"])
        self.assertFalse(ver["splits"]["holdout_evaluated"])

        # 4. Scoped notebook runner rejects legacy dicts, FX symbols, SCALPING, LightGBM/XGBoost/TCN, and models/v2/ output dirs
        with self.assertRaises(EligibilityViolationError):
            ns["build_v21_bilateral_style_bundle"](symbol="EURUSD", trading_style=TradingStyle.INTRADAY)
        with self.assertRaises(EligibilityViolationError):
            ns["build_v21_bilateral_style_bundle"](symbol="XAUUSD", trading_style=TradingStyle.SCALPING)
        with self.assertRaises(EligibilityViolationError):
            ns["run_v21_scoped_research_benchmark"](legacy_ds, output_dir="research/v2/experiments/xauusd_v21_baseline")
        for bad_fam in ("LightGBM", "XGBoost", "CatBoost", "TCN"):
            with self.assertRaises(EligibilityViolationError):
                ns["run_v21_scoped_research_benchmark"](
                    bi,
                    output_dir="research/v2/experiments/xauusd_v21_baseline",
                    model_families=(bad_fam,),
                )
        with self.assertRaises(EligibilityViolationError):
            ns["run_v21_scoped_research_benchmark"](
                bi,
                output_dir="models/v2/candidates",
                model_families=("RandomForest",),
            )
        with self.assertRaises(EligibilityViolationError):
            ns["save_scoped_research_artifacts"](
                provenance=bi["long"]["provenance"],
                style_name="INTRADAY",
                verification_report=ver,
                tournament_summary={},
                output_subdir="../../models/v2/evil",
            )


if __name__ == "__main__":
    unittest.main()
