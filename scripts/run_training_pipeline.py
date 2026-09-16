# scripts/run_training_pipeline.py
"""Complete training pipeline for Flux.

Orchestrates:
1. Data fetching and validation
2. Feature engineering
3. Model training and validation (walk-forward, embargo)
4. Benchmarking multiple candidates
5. Champion/challenger evaluation
6. Model registry updates
"""
import sys
import argparse
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.data_pipeline import DataPipeline
from app.benchmark import ModelBenchmark
from app.model_registry import ModelRegistry
from app.champion_challenger import ChampionChallenger


def main():
    parser = argparse.ArgumentParser(description="Flux Training Pipeline")
    parser.add_argument("--symbols", nargs="+", default=None, help="Symbols to train on")
    parser.add_argument("--timeframe", default="1m", help="Data timeframe")
    parser.add_argument("--limit", type=int, default=1000, help="Bars per symbol")
    parser.add_argument("--skip-fetch", action="store_true", help="Use existing data")
    parser.add_argument("--dry-run", action="store_true", help="Don't save models")
    args = parser.parse_args()

    print("=" * 60)
    print("FLUX TRAINING PIPELINE")
    print(f"Time: {datetime.now(timezone.utc).isoformat()}")
    print("=" * 60)

    # Step 1: Fetch and prepare data
    print("\n[1/5] Fetching data...")
    pipeline = DataPipeline(
        symbols=args.symbols,
        timeframe=args.timeframe,
        limit=args.limit,
    )

    if args.skip_fetch:
        # Load from existing parquet
        import pandas as pd
        data_dir = ROOT / "app" / "datasets"
        existing = list(data_dir.glob("*.parquet"))
        if existing:
            features = pd.read_parquet(existing[-1])
            metadata = {"version": "loaded", "source": str(existing[-1])}
            print(f"Loaded {len(features)} rows from {existing[-1]}")
        else:
            print("No existing data found, fetching...")
            features, metadata = pipeline.build_dataset()
    else:
        features, metadata = pipeline.build_dataset()

    print(f"Dataset: {features.shape[0]} rows, {features.shape[1]} cols")

    if not args.dry_run:
        pipeline.save_dataset(features, metadata)

    # Step 2: Initialize registry and benchmark
    print("\n[2/5] Initializing model registry...")
    registry = ModelRegistry()
    benchmark = ModelBenchmark(registry=registry)
    cc = ChampionChallenger(registry=registry)

    print(f"Registry summary: {registry.summary()}")

    # Step 3: Run benchmarks
    print("\n[3/5] Running model benchmarks...")

    # Split features and target for benchmarking
    # The features df doesn't have target, but models create it internally
    # We need to pass a df with raw OHLCV + symbol column
    # For now, we'll fetch fresh data for the benchmark
    try:
        df, news = pipeline.fetch_raw()
        results = benchmark.benchmark_all(df, news)
    except Exception as e:
        print(f"Benchmark failed: {e}")
        import traceback
        traceback.print_exc()
        results = {}

    # Step 4: Register results
    print("\n[4/5] Registering results...")
    if results:
        benchmark.register_results(results, df, news)

    # Step 5: Champion/challenger evaluation
    print("\n[5/5] Champion/challenger evaluation...")
    best_name = benchmark.select_best(results)
    print(f"Best candidate: {best_name}")

    if best_name and best_name in results and "error" not in results[best_name]:
        best_record = registry.best_candidate()
        if best_record:
            action, reason = cc.process_candidate(best_record)
            print(f"Action: {action}")
            print(f"Reason: {reason}")
        else:
            print("No candidate to evaluate")
    else:
        print("No valid candidates to promote")

    # Final status
    print("\n" + "=" * 60)
    print("TRAINING PIPELINE COMPLETE")
    print("=" * 60)
    print(f"\nRegistry summary: {registry.summary()}")
    print(f"\nChampion status: {cc.status_report()}")


if __name__ == "__main__":
    main()
