# Flux V2.1 CPU-only pre-fit verification

20 December 2026 · Recovery baseline `2613a91cff916f5927d0407db904d19d22a4ee9c`

**Bounded CPU verification passed. Full-history pre-fit verification remains blocked on available memory.** The global training gate is `LOCKED`. The notebook switch is `RUN_SCOPED_BASELINE_FIT = False`. The approved research scope remains native XAUUSD, intraday and long hold, with RandomForest. Actual estimator fits, model exports, broker connections and trades totaled zero. The suite uses synthetic estimator doubles and a mock MT5 rates fixture.

## Dataset and lock integrity

The private recovery manifest and all nine native XAUUSD files matched their recorded SHA-256 digests. The files total 180,874,057 bytes and include seven base native tracks and two complete native extensions. The bounded loader verified whole-file digests before running date-filtered reads against the canonical spec. The checks after verification matched the recovery snapshot.

| Asset | SHA-256 |
|---|---|
| Private dataset manifest | `9edd21c4573a520cf43546f5c0d78bb52767b469b336ac2d99b4394538e0e7f5` |
| Eligibility specification | `9717f2f6740dac69cd7d780451a3e804ca232d441edc6b903f9db8ad5bf17863` |
| XAUUSD scoped charter | `c1ab7ec7f69d44ebd524b78477050613b009b8408ac191e390db23ca3403e06e` |
| RF Barrier V1 champion and duplicate | `faa0e976a47567478efa6cac6229d44daf63bff4334a2f5535c015afa7a7c54a` |

The host exposed only the workspace's C: volume as a usable filesystem drive. BitLocker status access was denied. No separate owner-controlled encrypted backup destination was verified. No private files were transferred. The recovery manifest, market files and models stay local.

## Reproduce the checks

Run from the project root with the existing private files in place. The isolated environment used Python 3.12.10, NumPy 2.5.5, PyArrow 18.1.0 and standard-library unittest. No packages were installed. The notebook's optional fit stack, including scikit-learn, SciPy and joblib, was absent. The offline runner blocks real MT5 and estimator imports, network connection and process creation. It permits the suite's in-memory mock rates fixture. Use Python's default assertion settings.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
Get-FileHash FLUX_DATASET_MANIFEST.json
.venv\Scripts\python.exe -B flux_transfer.py
.venv\Scripts\python.exe -B -m scripts.v2.cpu_prefit_verify tests
.venv\Scripts\python.exe -B -m scripts.v2.cpu_prefit_verify bounded
```

| Measured check | Outcome | Elapsed | Peak process working set |
|---|---|---:|---:|
| V2 suite | 101 passed, zero failures/errors/skips | 54.17 s | 252.92 MiB |
| Existing readiness diagnostics and bilateral checks, bounded | Passed | 20.12 s | 162.89 MiB |

The full-history resource check measured 3,918.61 MiB physical RAM, 394.55 MiB available and 1,155.07 MiB free disk. The existing estimate required 817.98 MiB available for the nine-file input selection. The full diagnostic loads all seven native timeframes together before applying its bar limits. Its peak was never measured. The bounded run used loader date pushdown from 2019-08-01 through 2019-10-31 UTC and capped each diagnostic style at 750 primary bars. The notebook contract and setup ran through the suite. The original full-depth Step 8 and archive generation remain outstanding.

## Evidence and corrections

- The V2 suite checked feature invariance under future-bar perturbation, completed higher-timeframe and daily-session alignment, UTC ordering and duplicate detection, gap invalidation, native source and instrument eligibility, pinned provenance, transaction-cost arithmetic and notebook gate behavior.
- The bounded diagnostic produced aligned samples for all four styles. Its aligned counts were 339 for scalping, 427 for intraday, 544 for short hold and 198 for long hold. Scalping and short hold were diagnostic paths only. The historical window is for verification. Its strategy summaries are unsuitable as evidence for final holdout performance.
- The bilateral checks used 44 features per approved style. Each had four walk-forward folds. Intraday had 3,871 train/validation, 816 test and 834 holdout rows with a 7,200-second embargo. Long hold had 125, 17 and 30 rows with an 86,400-second embargo. The runner verified masks from the signal through the scheduled horizon and disjoint chronological partitions. It checked label availability plus embargo at each walk-forward seam and at both outer seams. The check reports holdout counts and boundaries without scoring or selecting against that partition. A fresh final evaluation window still needs independent confirmation before any training.
- Fixed purging for shared forward targets. An early TP or SL exit could precede the last bar read by a fixed-horizon market target. The shared split now uses the actual scheduled horizon bar close, which also bounds SHORT-side outcome availability. Original exit timestamps remain available. The regression assertion covers an early-exit fixture and both outer and walk-forward seams.
- Fixed unavailable SHORT regression outcomes. The benchmark view now maps them to NaN so the existing finite-label filter excludes them from MFE, MAE and hold-duration tasks. The test exercises the original zero-placeholder case. The raw target representation and strategy rules remain intact.

## Next action

Verify a separate owner-controlled encrypted backup destination and use the recovery transfer procedure. On a CPU host with sufficient free memory, run the original full-history no-fit checks for intraday and long hold with the reviewed source at this checkpoint. Record per-fold label availability, final holdout boundaries and peak working set. Keep the original Colab archive as historical evidence. Confirm the final holdout's prior exposure before seeking separate authorization for any fit.
