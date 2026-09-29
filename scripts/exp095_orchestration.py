#!/usr/bin/env python3
"""EXP-095: Experiment orchestration — collect results from running experiments.

Checks status of EXP-092, EXP-093, EXP-094 and determines next steps.
This is a script-writing task, not an experiment.
"""
import json
from pathlib import Path

def check_experiment_status(exp_id):
    """Check if an experiment has produced results."""
    result_file = Path(f"models/{exp_id}_results.json")
    if result_file.exists():
        try:
            data = json.loads(result_file.read_text())
            return {"status": "completed", "data": data}
        except Exception as e:
            return {"status": "error", "error": str(e)}
    return {"status": "running"}

def main():
    experiments = ["exp092", "exp093", "exp094"]
    statuses = {}
    for exp in experiments:
        statuses[exp] = check_experiment_status(exp)

    print("=" * 70)
    print("EXPERIMENT STATUS CHECK")
    print("=" * 70)
    for exp, status in statuses.items():
        print(f"\n{exp}:")
        print(f"  Status: {status['status']}")
        if 'data' in status:
            data = status['data']
            if 'summary' in data:
                print(f"  Summary: {json.dumps(data['summary'], indent=4)}")
            elif 'best_threshold' in data:
                print(f"  Best threshold: {data['best_threshold']}")
                print(f"  Best PnL: {data.get('best_pnl', 'N/A')}")
            else:
                print(f"  Data keys: {list(data.keys())}")

    # Determine next steps based on status
    completed = [exp for exp, s in statuses.items() if s['status'] == 'completed']
    running = [exp for exp, s in statuses.items() if s['status'] == 'running']

    print(f"\n{'='*70}")
    print(f"Completed: {completed}")
    print(f"Running: {running}")

    if running:
        print(f"\nWaiting for {running} to complete before proceeding.")
        print(f"Cannot start new experiments until current ones finish.")
    elif completed:
        print(f"\nAll experiments complete. Analyzing results and determining next steps.")

    print("\nDONE")

if __name__ == "__main__":
    main()
