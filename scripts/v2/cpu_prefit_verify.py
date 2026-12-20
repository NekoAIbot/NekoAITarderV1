"""Run the offline V2 suite or bounded XAUUSD diagnostics from the repo root."""

import argparse
import builtins
import ctypes
from ctypes import wintypes
import io
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest


def guard_offline():
    blocked = {
        "MetaTrader5", "sklearn", "joblib", "tensorflow", "torch",
        "xgboost", "lightgbm", "catboost",
    }
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "MetaTrader5" and isinstance(sys.modules.get(name), SimpleNamespace):
            return sys.modules[name]  # Synthetic rates fixture used by the pagination test.
        if name.partition(".")[0] in blocked:
            raise ImportError(f"Disabled during CPU pre-fit verification: {name}")
        return original_import(name, *args, **kwargs)

    def audit(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "subprocess.Popen", "os.system"}:
            raise RuntimeError(f"Disabled during CPU pre-fit verification: {event}")

    builtins.__import__ = guarded_import
    sys.addaudithook(audit)


def peak_working_set_mib():
    if sys.platform != "win32":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD), ("faults", wintypes.DWORD),
            ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
            ("peak_paged", ctypes.c_size_t), ("paged", ctypes.c_size_t),
            ("peak_nonpaged", ctypes.c_size_t), ("nonpaged", ctypes.c_size_t),
            ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t),
        ]

    read = ctypes.windll.psapi.GetProcessMemoryInfo
    read.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    read.restype = wintypes.BOOL
    handle = ctypes.windll.kernel32.GetCurrentProcess
    handle.restype = wintypes.HANDLE
    counters = Counters()
    counters.size = ctypes.sizeof(counters)
    if not read(handle(), ctypes.byref(counters), counters.size):
        raise ctypes.WinError()
    return round(counters.peak_working_set / (1024 ** 2), 2)


def bounded_diagnostics():
    import numpy as np
    from scripts.v2.eligibility_enforcer import EligibilityEnforcer
    from scripts.v2.xauusd_experiment import (
        TF_SECONDS, check_memory_preflight, get_default_xauusd_style_profiles,
        prepare_bilateral_style_datasets, prepare_short_benchmark_dataset,
        run_xauusd_readiness_diagnostics,
    )

    class WindowedEnforcer(EligibilityEnforcer):
        def load_eligible_series(self, *args, **kwargs):
            kwargs.setdefault("start_utc", "2019-08-01T00:00:00+00:00")
            kwargs.setdefault("end_utc", "2019-10-31T00:00:00+00:00")
            return super().load_eligible_series(*args, **kwargs)

    resources = check_memory_preflight()
    if not resources["sufficient"]:
        raise RuntimeError(f"Insufficient resources for bounded diagnostics: {resources}")
    enforcer = WindowedEnforcer(require_unlocked_gate=False, verify_manifests_on_init=True)
    profiles = get_default_xauusd_style_profiles()
    report = run_xauusd_readiness_diagnostics(
        enforcer=enforcer,
        span_bars_by_tf={profile.primary_timeframe: 750 for profile in profiles.values()},
        include_recent_2500_comparison=False,
    )
    assert report["spec_gate_status"] == "LOCKED"
    print("Bounded styles", {k: (v["span_bars"], v["aligned_samples"])
                             for k, v in report["style_readiness"].items()})
    bundles = {
        tf: enforcer.load_eligible_series("XAUUSD", tf, track="native",
                                          mode="daily" if tf == "D1" else "dense_intraday")
        for tf in report["native_xauusd_coverage"]
    }
    for style, profile in profiles.items():
        if style.value not in {"INTRADAY", "LONG_HOLD"}:
            continue
        bundle = bundles[profile.primary_timeframe]
        bilateral = prepare_bilateral_style_datasets(
            bundle, profile, aligned_mtf_bundles=bundles, m1_bundle=bundles["M1"],
            feature_dtype=np.float32,
        )
        data = bilateral["long"]
        split = data["split_plan"]
        signal = data["signal_timestamps_utc"]
        bars = data["signal_bars"]
        ends = bars + profile.target_hold_bars
        for start, end in zip(bars, ends):
            assert bundle.is_eligible[start:end + 1].all()
            assert not bundle.is_discontinuity[start + 1:end + 1].any()
        ready = bundle.timestamps_utc[ends] + TF_SECONDS[profile.primary_timeframe]
        np.testing.assert_array_equal(data["label_available_timestamps_utc"], ready)
        for earlier, later in [(split.train_val_idx, split.test_idx),
                               (split.test_idx, split.untouched_holdout_idx),
                               *split.walk_forward_folds]:
            assert earlier[-1] < later[0]
            assert (ready[earlier] < signal[later[0]] - split.embargo_seconds).all()
        short = prepare_short_benchmark_dataset(bilateral)
        invalid_short = ~bilateral["short_targets"]["short_valid_mask"]
        for key in ("y_mfe_pips", "y_mae_pips", "y_hold_bars"):
            assert np.isnan(short[key][invalid_short]).all()
        print(style.value, "features", len(data["feature_names"]), "split rows",
              *(len(i) for i in (split.train_val_idx, split.test_idx, split.untouched_holdout_idx)),
              "folds", len(split.walk_forward_folds), "embargo seconds", split.embargo_seconds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("tests", "bounded"))
    args = parser.parse_args()
    guard_offline()
    import pyarrow as pa
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    notebook = next(Path("research/v2/notebooks").glob("*.ipynb"))
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    assert any(line.startswith("RUN_SCOPED_BASELINE_FIT = False")
               for cell in cells if cell["cell_type"] == "code" for line in cell["source"])
    start = time.monotonic()
    try:
        if args.mode == "bounded":
            bounded_diagnostics()
        else:
            from contextlib import redirect_stdout
            with redirect_stdout(io.StringIO()):
                suite = unittest.defaultTestLoader.discover("tests/v2", pattern="test_*.py")
                result = unittest.TextTestRunner().run(suite)
            if not result.wasSuccessful():
                sys.exit(1)
    finally:
        print("Elapsed seconds", round(time.monotonic() - start, 2),
              "peak working set MiB", peak_working_set_mib(), flush=True)


if __name__ == "__main__":
    main()
