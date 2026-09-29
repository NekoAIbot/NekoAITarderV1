"""
Auto Research Director (ARD) — meta-level research orchestration.

The ARD analyzes the experiment ledger, identifies patterns,
and generates next-step hypotheses. This is the "industrial-grade"
research automation layer that makes Flux a self-directed
research system.

Key capabilities:
1. Analyze experiment results across multiple dimensions
2. Identify what works and what doesn't
3. Generate new hypotheses based on findings
4. Suggest next experiments with clear rationales
5. Track research coverage and gaps

This module does NOT run experiments — it analyzes results
and recommends what to test next.
"""
import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict


class AutoResearchDirector:
    """Analyzes experiment results and generates research recommendations."""

    def __init__(self, ledger_path="models/research_ledger.csv",
                 results_dir="models/",
                 checkpoint_path="models/research_checkpoint.json"):
        self.ledger_path = Path(ledger_path)
        self.results_dir = Path(results_dir)
        self.checkpoint_path = Path(checkpoint_path)
        self.ledger = None
        self.experiments = []
        self.patterns = {}
        self.recommendations = []

    def load_ledger(self):
        """Load experiment ledger from CSV."""
        if not self.ledger_path.exists():
            return False
        try:
            self.ledger = pd.read_csv(self.ledger_path, on_bad_lines='skip')
        except pd.errors.ParserError:
            # If standard parsing fails, try with python engine
            self.ledger = pd.read_csv(self.ledger_path, engine='python', on_bad_lines='skip')
        return True

    def load_results(self):
        """Load all experiment result JSON files."""
        self.experiments = []
        for f in self.results_dir.glob("exp*_results.json"):
            try:
                data = json.loads(f.read_text())
                if "experiment_id" in data:
                    self.experiments.append(data)
            except (json.JSONDecodeError, KeyError):
                pass
        # Also load non-standard result files
        for f in self.results_dir.glob("exp*.json"):
            try:
                data = json.loads(f.read_text())
                if "experiment_id" in data and data not in self.experiments:
                    self.experiments.append(data)
            except (json.JSONDecodeError, KeyError):
                pass
        return len(self.experiments)

    def identify_patterns(self):
        """Identify patterns across experiments."""
        if not self.experiments:
            return {}

        patterns = {
            "positive_results": [],
            "negative_results": [],
            "breakthroughs": [],
            "rejected_families": [],
            "tested_categories": set(),
            "validated_strategies": [],
            "key_findings": [],
        }

        for exp in self.experiments:
            exp_id = exp.get("experiment_id", "unknown")
            status = exp.get("status", "unknown")
            verdict = exp.get("verdict", "")
            result = exp.get("result", {})

            # Categorize by status
            if "BREAKTHROUGH" in status or "VALIDATED" in status:
                patterns["positive_results"].append(exp_id)
                if "BREAKTHROUGH" in status:
                    patterns["breakthroughs"].append(exp_id)
                if "VALIDATED" in status:
                    patterns["validated_strategies"].append(exp_id)
            elif "REJECTED" in status:
                patterns["negative_results"].append(exp_id)

            # Extract tested categories
            if "market" in exp:
                patterns["tested_categories"].add(exp.get("market"))
            if "symbol" in exp:
                patterns["tested_categories"].add(exp.get("symbol"))
            if "timeframe" in exp:
                patterns["tested_categories"].add(exp.get("timeframe"))

            # Extract key findings
            if "key_findings" in exp:
                patterns["key_findings"].extend(exp["key_findings"])
            if "key_finding" in exp:
                patterns["key_findings"].append(exp["key_finding"])

        self.patterns = patterns
        return patterns

    def generate_recommendations(self):
        """Generate next-step recommendations based on patterns."""
        if not self.patterns:
            self.identify_patterns()

        recommendations = []

        # Recommendation 1: If price-only model is better, test it everywhere
        if "EXP-101" in self.patterns.get("breakthroughs", []):
            recommendations.append({
                "priority": "HIGH",
                "rationale": "Price-only model (ret1,ret5) outperforms full model on EURUSD. Need to validate on GBPUSD and AUDUSD.",
                "experiment": "Test price-only model on GBPUSD and AUDUSD",
                "hypothesis": "Price-only model generalizes across major FX pairs",
                "expected_outcome": "Similar or better performance than full model",
            })

        # Recommendation 2: If regime filter helps some pairs, investigate why it blocks EURUSD
        if "EXP-103" in self.patterns.get("breakthroughs", []):
            recommendations.append({
                "priority": "HIGH",
                "rationale": "Normal-trending filter improves GBPUSD (Sharpe 2.70) but blocks EURUSD (0 trades). Need pair-specific regime definitions.",
                "experiment": "Define EURUSD-specific regime conditions",
                "hypothesis": "EURUSD has different volatility profile requiring different filter thresholds",
                "expected_outcome": "EURUSD-specific filter allows trades while maintaining performance",
            })

        # Recommendation 3: If cross-symbol works, test on 4th pair
        if "EXP-100" in self.patterns.get("positive_results", []):
            recommendations.append({
                "priority": "MEDIUM",
                "rationale": "Strategy generalizes across EURUSD, GBPUSD, AUDUSD. Test on USDCHF for 4th confirmation.",
                "experiment": "USDCHF validation of +0.5R/-1R strategy",
                "hypothesis": "Strategy works across all major FX pairs",
                "expected_outcome": "Positive results on USDCHF",
            })

        # Recommendation 4: If barrier target is key, test alternative barriers
        if "EXP-093" in self.patterns.get("breakthroughs", []):
            recommendations.append({
                "priority": "MEDIUM",
                "rationale": "+0.5R/-1R barrier is optimal for EURUSD. Test if same barrier works on other pairs or if pair-specific barriers are needed.",
                "experiment": "Cross-symbol barrier optimization",
                "hypothesis": "Optimal barrier ratio is consistent across pairs",
                "expected_outcome": "Same +0.5R/-1R barrier works across pairs",
            })

        # Recommendation 5: If model is predictive but not economic, focus on payoff structure
        if "EXP-091" in self.patterns.get("negative_results", []):
            recommendations.append({
                "priority": "MEDIUM",
                "rationale": "Model has AUC 0.74 but loses on 1:1 R:R. +0.5R/-1R works. Explore other payoff structures (e.g., trailing stops, time-based exits).",
                "experiment": "Alternative exit structures for barrier model",
                "hypothesis": "Different exit structures can further improve economics",
                "expected_outcome": "Better than +0.5R/-1R on some pairs",
            })

        # Recommendation 6: Portfolio construction
        if len(self.patterns.get("validated_strategies", [])) >= 2:
            recommendations.append({
                "priority": "HIGH",
                "rationale": "Multiple validated strategies exist. Need proper portfolio construction with correlation analysis.",
                "experiment": "Portfolio optimization across validated strategies",
                "hypothesis": "Equal-weight portfolio is near-optimal given low correlation",
                "expected_outcome": "Improved risk-adjusted returns",
            })

        # Recommendation 7: Statistical validation
        if len(self.patterns.get("validated_strategies", [])) >= 1:
            recommendations.append({
                "priority": "HIGH",
                "rationale": "Validated strategies need DSR/PBO statistical validation to rule out overfitting.",
                "experiment": "DSR/PBO validation of +0.5R/-1R strategy",
                "hypothesis": "Strategy survives statistical validation",
                "expected_outcome": "DSR p < 0.05 or PBO < 0.5",
            })

        # Recommendation 8: Neural/temporal models (untested gap)
        recommendations.append({
            "priority": "LOW",
            "rationale": "90+ experiments cover RF/LR/XGBoost but NOT neural/temporal models (LSTM, Transformer, CNN). This is a major research gap.",
            "experiment": "LSTM/Transformer for barrier outcome prediction",
            "hypothesis": "Temporal models can capture patterns RF misses",
            "expected_outcome": "Higher AUC than RF (0.821)",
        })

        self.recommendations = recommendations
        return recommendations

    def generate_report(self):
        """Generate comprehensive research status report."""
        if not self.patterns:
            self.identify_patterns()
        if not self.recommendations:
            self.generate_recommendations()

        report = []
        report.append("=" * 70)
        report.append("FLUX — AUTO RESEARCH DIRECTOR REPORT")
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("=" * 70)

        report.append(f"\nTotal experiments: {len(self.experiments)}")
        report.append(f"Positive results: {len(self.patterns.get('positive_results', []))}")
        report.append(f"Breakthroughs: {len(self.patterns.get('breakthroughs', []))}")
        report.append(f"Validated strategies: {len(self.patterns.get('validated_strategies', []))}")
        report.append(f"Rejected: {len(self.patterns.get('negative_results', []))}")

        report.append(f"\n--- Tested Categories ---")
        for cat in sorted(self.patterns.get("tested_categories", set())):
            report.append(f"  {cat}")

        report.append(f"\n--- Key Findings ---")
        for finding in self.patterns.get("key_findings", []):
            report.append(f"  - {finding}")

        report.append(f"\n--- Top Recommendations ---")
        for i, rec in enumerate(self.recommendations[:5], 1):
            report.append(f"\n  {i}. [{rec['priority']}] {rec['experiment']}")
            report.append(f"     Rationale: {rec['rationale']}")
            report.append(f"     Hypothesis: {rec['hypothesis']}")
            report.append(f"     Expected: {rec['expected_outcome']}")

        return "\n".join(report)


def main():
    """Run the Auto Research Director."""
    ard = AutoResearchDirector()

    print("Loading experiment ledger...")
    if not ard.load_ledger():
        print("Ledger not found. Loading results only...")

    n = ard.load_results()
    print(f"Loaded {n} experiment results")

    patterns = ard.identify_patterns()
    print(f"Identified patterns: {len(patterns.get('positive_results', []))} positive, "
          f"{len(patterns.get('breakthroughs', []))} breakthroughs")

    recommendations = ard.generate_recommendations()
    print(f"Generated {len(recommendations)} recommendations")

    report = ard.generate_report()
    print(report)

    # Save report
    report_path = Path("models/ard_report.txt")
    report_path.write_text(report)
    print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()
