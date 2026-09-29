#!/usr/bin/env python3
"""Flux Small-Account Survivability Test — Phase 15.

Tests whether the architecture remains valid for extremely small accounts.
Does NOT guarantee profit. Tests correct calculations and rejection behavior.
"""
import json
from pathlib import Path

# Deriv specifications (from compatibility audit)
DERIV_SPECS = {
    "EURUSD": {"contract_size": 100000, "min_size": 0.01, "pip_size": 0.0001, "pip_value_per_lot": 10.0, "margin_rate": 0.001, "min_spread_pips": 0.44},
    "GBPUSD": {"contract_size": 100000, "min_size": 0.01, "pip_size": 0.0001, "pip_value_per_lot": 10.0, "margin_rate": 0.001, "min_spread_pips": 1.4},
    "AUDUSD": {"contract_size": 100000, "min_size": 0.01, "pip_size": 0.0001, "pip_value_per_lot": 10.0, "margin_rate": 0.001, "min_spread_pips": 0.16},
    "USDCHF": {"contract_size": 100000, "min_size": 0.01, "pip_size": 0.0001, "pip_value_per_lot": 10.0, "margin_rate": 0.001, "min_spread_pips": 0.5},
    "XAUUSD": {"contract_size": 100, "min_size": 0.01, "point_size": 0.01, "point_value_per_lot": 1.0, "margin_rate": 0.0013, "min_spread_points": 0.16},
}

# Risk limits
RISK_PER_TRADE = 0.01  # 1% of equity
MAX_EXPOSURE = 0.25  # 25% of equity in margin


def test_account(account_equity: float, symbol: str, price: float, atr: float) -> dict:
    """
    Test if an account can trade a symbol.
    
    Returns detailed result with rejection reason if applicable.
    """
    spec = DERIV_SPECS[symbol]
    min_lots = spec["min_size"]
    
    # Calculate minimum margin
    min_margin = min_lots * spec["contract_size"] * price * spec["margin_rate"]
    
    # Calculate spread cost
    if "pip_value_per_lot" in spec:
        spread_cost = spec["min_spread_pips"] * spec["pip_value_per_lot"] * min_lots
    else:
        spread_cost = spec["min_spread_points"] * spec["point_value_per_lot"] * min_lots
    
    # Calculate risk per trade at minimum size
    if "pip_value_per_lot" in spec:
        atr_pips = atr / spec["pip_size"]
        risk_per_trade = atr_pips * spec["pip_value_per_lot"] * min_lots
    else:
        atr_points = atr / spec["point_size"]
        risk_per_trade = atr_points * spec["point_value_per_lot"] * min_lots
    
    # Total cost to open minimum position
    total_cost = min_margin + spread_cost + risk_per_trade
    
    # Check if account can afford minimum position
    if account_equity < total_cost:
        return {
            "account_equity": account_equity,
            "symbol": symbol,
            "trade_possible": False,
            "reason": f"Account too small for required risk constraint",
            "details": {
                "min_margin": round(min_margin, 2),
                "spread_cost": round(spread_cost, 2),
                "risk_per_trade": round(risk_per_trade, 2),
                "total_cost": round(total_cost, 2),
                "shortfall": round(total_cost - account_equity, 2),
            },
            "max_safe_risk": 0.0,
        }
    
    # CRITICAL: Check if minimum position risk exceeds desired risk
    desired_risk = account_equity * RISK_PER_TRADE
    if risk_per_trade > desired_risk:
        return {
            "account_equity": account_equity,
            "symbol": symbol,
            "trade_possible": False,
            "reason": f"Broker minimum position exceeds permitted account risk",
            "details": {
                "min_margin": round(min_margin, 2),
                "spread_cost": round(spread_cost, 2),
                "risk_per_trade_min": round(risk_per_trade, 2),
                "desired_risk": round(desired_risk, 2),
                "risk_excess": round(risk_per_trade - desired_risk, 2),
            },
            "max_safe_risk": 0.0,
        }
    
    # Calculate maximum safe risk
    max_risk_amount = account_equity * RISK_PER_TRADE
    
    if "pip_value_per_lot" in spec:
        atr_pips = atr / spec["pip_size"]
        risk_per_lot = atr_pips * spec["pip_value_per_lot"]
    else:
        atr_points = atr / spec["point_size"]
        risk_per_lot = atr_points * spec["point_value_per_lot"]
    
    if risk_per_lot <= 0:
        return {
            "account_equity": account_equity,
            "symbol": symbol,
            "trade_possible": False,
            "reason": "Invalid ATR",
            "details": {},
            "max_safe_risk": 0.0,
        }
    
    # Maximum lots based on risk
    max_lots_by_risk = max_risk_amount / risk_per_lot
    max_lots_by_risk = max(max_lots_by_risk, min_lots)
    max_lots_by_risk = round(max_lots_by_risk, 2)
    
    # Maximum lots based on margin
    max_margin = account_equity * MAX_EXPOSURE
    max_lots_by_margin = max_margin / (spec["contract_size"] * price * spec["margin_rate"])
    max_lots_by_margin = max(max_lots_by_margin, min_lots)
    max_lots_by_margin = round(max_lots_by_margin, 2)
    
    # Actual maximum is the minimum of the two
    actual_max_lots = min(max_lots_by_risk, max_lots_by_margin)
    
    # Calculate actual risk at maximum size
    actual_risk = risk_per_lot * actual_max_lots
    actual_risk_percent = (actual_risk / account_equity) * 100
    
    return {
        "account_equity": account_equity,
        "symbol": symbol,
        "trade_possible": True,
        "reason": "OK",
        "details": {
            "min_margin": round(min_margin, 2),
            "spread_cost": round(spread_cost, 2),
            "risk_per_trade_min": round(risk_per_trade, 2),
            "total_cost_min": round(total_cost, 2),
            "max_lots_by_risk": max_lots_by_risk,
            "max_lots_by_margin": max_lots_by_margin,
            "actual_max_lots": actual_max_lots,
        },
        "max_safe_risk": round(actual_risk, 2),
        "max_safe_risk_percent": round(actual_risk_percent, 2),
    }


def main():
    print("=" * 70)
    print("Flux Small-Account Survivability Test — Phase 15")
    print("=" * 70)
    
    # Test data
    test_prices = {
        "EURUSD": 1.0850,
        "GBPUSD": 1.2650,
        "AUDUSD": 0.6550,
        "USDCHF": 0.8850,
        "XAUUSD": 2650.00,
    }
    
    test_atr = {
        "EURUSD": 0.0035,
        "GBPUSD": 0.0045,
        "AUDUSD": 0.0030,
        "USDCHF": 0.0032,
        "XAUUSD": 25.00,
    }
    
    # Test accounts
    usd_accounts = [1, 2, 5, 10, 20, 50, 100]
    ngn_accounts = [2000, 5000, 10000, 20000]
    
    all_results = []
    
    print("\n--- USD Accounts ---")
    for account in usd_accounts:
        for symbol in ["EURUSD", "XAUUSD"]:
            result = test_account(account, symbol, test_prices[symbol], test_atr[symbol])
            all_results.append(result)
            
            if symbol == "EURUSD":
                status = "TRADE POSSIBLE" if result["trade_possible"] else "CANNOT TRADE"
                print(f"\n${account}: {status}")
                if not result["trade_possible"]:
                    print(f"  Reason: {result['reason']}")
                    print(f"  Shortfall: ${result['details'].get('shortfall', 0)}")
                else:
                    print(f"  Max safe risk: ${result['max_safe_risk']} ({result['max_safe_risk_percent']}%)")
                    print(f"  Max lots: {result['details']['actual_max_lots']}")
    
    print("\n--- NGN Accounts ---")
    for account_ngn in ngn_accounts:
        account_usd = account_ngn / 1500.0
        for symbol in ["EURUSD", "XAUUSD"]:
            result = test_account(account_usd, symbol, test_prices[symbol], test_atr[symbol])
            all_results.append(result)
            
            if symbol == "EURUSD":
                status = "TRADE POSSIBLE" if result["trade_possible"] else "CANNOT TRADE"
                print(f"\n₦{account_ngn} (~${account_usd:.2f}): {status}")
                if not result["trade_possible"]:
                    print(f"  Reason: {result['reason']}")
                else:
                    print(f"  Max safe risk: ${result['max_safe_risk']} ({result['max_safe_risk_percent']}%)")
    
    # Summary
    print("\n" + "=" * 70)
    print("SURVIVABILITY SUMMARY")
    print("=" * 70)
    
    for account in usd_accounts:
        results = [r for r in all_results if r["account_equity"] == account]
        can_trade = any(r["trade_possible"] for r in results)
        if can_trade:
            max_risk = max(r["max_safe_risk"] for r in results if r["trade_possible"])
            print(f"  ${account}: CAN TRADE (max risk ${max_risk})")
        else:
            print(f"  ${account}: CANNOT TRADE")
    
    # Save results
    Path("models/small_account_survivability.json").write_text(json.dumps({
        "test_date": "2026-09-20",
        "risk_per_trade": RISK_PER_TRADE,
        "max_exposure": MAX_EXPOSURE,
        "results": all_results,
    }, indent=2))
    print("\nResults saved to models/small_account_survivability.json")
    print("\nDONE")


if __name__ == "__main__":
    main()
