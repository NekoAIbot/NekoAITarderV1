# Flux recovery checkpoint | 20 December 2026

**Recovered through local V2.1 pre-fit package verification.** The remote rehearsal was never completed. Keep the global gate locked, all fitting disabled and V1 unchanged. The public GitHub source backup and the private local dataset inventory have different coverage. An independent private backup of the data is still needed.

## Development continuity

- The original main history contains 57 commits through cebce84. MODEL_IDENTITY.md and the frozen V1 configuration identify RF Barrier v1.0. The untracked V1 binary matches the tracked champion byte for byte. Older app/models neural and tree checkpoints, production regime models, research ledger, backtest report and experiment reports remain in place. Artifact presence cannot establish compatibility or profitability.
- Runtime includes run.py, run_paper_signal.py, app/risk_manager.py, app/models/risk_decision.py, app/mt5_handler.py, app/execution_model.py, app/backtester.py, logging and summary paths. MT5 includes real order and position functions. No runtime, terminal, scheduler or broker was started by this audit. No independent live or demo reliability verdict.
- The uncommitted V2 work included retrieval, pagination and depth extensions, native and M1-derived tracks, eligibility enforcement, feature and barrier pipelines, multi-timeframe and short-horizon logic, styles, strategies, tournament, inference and user controls. Retained scratch diagnostics are historical utilities. Some contact terminals or write files if executed. Never bulk-run them.
- Follow CLAUDE.md, MODEL_IDENTITY.md, the original forensic plan and reports in data/v2/v2.1_expanded/forensic_audit, the adversarial review, consolidated remediation, XAUUSD experiment and pre-fit report in sequence. The November 26 coverage evidence records 68 passes. The consolidated report records 90 passes at a later stage. These are prior observations, not fresh test runs. Full-depth strategy performance, independent economics and operational acceptance remain unverified.
- The 28 November pre-fit report stops before upload, notebook steps 1–8, remote tests and result retrieval. No retrieved pre-fit results or V2 champion found. This audit matched the archive SHA-256 and all 46 internal members against the upload manifest and working copies. Notebook outputs are empty and the fit flag is false. Canonical spec and scoped charter hashes match the report. The charter allows only native XAUUSD intraday and long-hold RF research and forbids execution and production export.

## Data and integrity

FLUX_DATASET_MANIFEST.json is private and local. It covers 441 Parquet and 242 market ZIP files, totaling 4,354,674,733 stored bytes. The 22,642,414,651 decoded bytes combine Arrow record batches with expanded ZIP member lengths. This is a processing-volume estimate, not peak RAM. Counts include overlapping windows, raw copies and derived tracks. The separate upload archive repeats project files and is excluded from market totals.

| Instrument | Files |
|---|---:|
| XAUUSD | 40 |
| EURUSD | 185 |
| AUDUSD, GBPUSD, USDCHF, USDJPY | 66 each |
| BTCUSDT, ETHUSDT | 97 each |

The inventory includes six tick files and M1, M5, M15, M30, H1, H4 and D1 bars. Gold complete-native M1 has 5,530,422 rows from 2011-01-02 to 2026-11-20. M5 has 1,109,565. The base native M15 and H4 have 370,593 and 25,167. Gold ticks cover only about two hours on November 13. Stored bars carry OHLC and, where available, volume and spread. Feature, regime, volatility and label generation code exists. No standalone verified V2 training matrix or trained V2 artifact was found. Source attribution is inferred from paths and acquisition code. No additional accessible external data root was identified in project references. Historical Drive targets were reported unpopulated. Unmounted stores remain unverified.

- 79 market files repeat an earlier SHA-256. Unique market payloads occupy 3,241,448,949 bytes. Repeated time keys totaled 3,582 within files, with 2,039 exact duplicate rows detected across 34 files. The two malformed tables lack usable keys. Never pool these tracks as independent samples. No archive read failures detected. The two processed crypto tables have numeric-looking column names and extensive missingness. Quarantine both. Two February 2018 Binance archives show irregular hourly steps. Normalize millisecond versus microsecond epochs by source.
- 34 HistData archives contain backward time steps. Resolve source clock and DST before converting. Six tick files repeat millisecond keys. Distinguish separate quotes from repeated rows. Long intervals in 527 files include ordinary closures. Audit against broker calendars. The EURUSD monthly raw sequence lacks December 2025 relative to a full 2016–25 grid.
- The locked spec records a USDCHF M1 July 2002 gap of 6,863 bars and missing EURUSD higher bars on 2009-04-01. Prior reports describe subsequent enforcement work. Reconcile the original integration blocker against current loaders and tests without altering the pinned spec. No gap was filled here.
- Legacy scripts/production_train.py uses a forward return label and a percentile of predictions. Audit label endpoints and freeze the cutoff on past validation scores before using that logic prospectively. See FLUX_CPU_TRAINING_READINESS.md for current split, alignment, cost and risk findings.

## Security and next action

The authenticated repository is public. Prior history already contains data, model binaries and trade logs. Existing exposure requires owner review of redistribution rights and access. No history edits or visibility changes were made. The new backup excludes original account-bearing files, raw data, private bundle, eligibility samples and model binaries. Redacted copies under recovery/redacted preserve source context. See FLUX_BACKUP_VERIFICATION.md for verification and transfer.

Resume with a private, CPU-only, no-fit reproduction of the pre-fit checks after secure transfer and dependency validation. Reconcile locked eligibility and data masks, collect evidence, then stop for approval. Do not restart acquisition, train, change trading architecture or enable MT5.
