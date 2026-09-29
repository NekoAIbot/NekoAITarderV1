#!/usr/bin/env python3
"""Flux Small-Account Feasibility Test — Phase 5.

Tests whether Flux can physically trade various account sizes
using actual Deriv instrument specifications.
"""
import json
from pathlib import Path

# Deriv actual specifications
DERIV_SPECS = {
    "EURUSD": {
        "contract_size": 100000, "min_size": 0.01,
        "min_spread_pips": 0.44, "max_leverage": 1000,
        "margin_rate": 0.001, "pip_size": 0.0001,
        "pip_value_per_lot": 10.0,
    },
    "GBPUSD": {
        "contract_size": 100000, "min_size": 0.01,
        "min_spread_pips": 1.4, "max_leverage": 1000,
        "margin_rate": 0.001, "pip_size": 0.0001,
        "pip_value_per_lot": 10.0,
    },
    "AUDUSD": {
        "contract_size": 100000, "min_size": 0.01,
        "min_spread_pips": 0.16, "max_leverage": 1000,
        "margin_rate": 0.001, "pip_size": 0.0001,
        "pip_value_per_lot": 10.0,
    },
    "USDCHF": {
        "contract_size": 100000, "min_size": 0.01,
        "min_spread_pips": 0.5, "max_leverage": 1000,
        "margin_rate": 0.001, "pip_size": 0.0001,
        "pip_value_per_lot": 10.0,
    },
    "XAUUSD": {
        "contract_size": 100, "min_size": 0.01,
        "min_spread_points": 0.16, "max_leverage": 800,
        "margin_rate": 0.0013, "point_size": 0.01,
        "point_value_per_lot": 1.0,
    },
}

# Sample prices and ATR (from research data)
TEST_DATA = {
    "EURUSD": {"price": 1.0850, "atr": 0.0035},  # 35 pips
    "GBPUSD": {"price": 1.2650, "atr": 0.0045},  # 45 pips
    "AUDUSD": {"price": 0.6550, "atr": 0.0030},  # 30 pips
    "USDCHF": {"price": 0.8850, "atr": 0.0032},  # 32 pips
    "XAUUSD": {"price": 2650.00, "atr": 25.00},  # $25
}

# Validated strategy parameters
STRATEGY = {
    "tp_mult": 0.5,  # +0.5R take profit
    "sl_mult": 1.0,  # -1R stop loss
    "hold_bars": 3,
    "prob_threshold": 0.55,
    "risk_per_trade": 0.01,  # 1% risk per trade (conservative)
}


def calculate_margin(symbol, lots, price):
    spec = DERIV_SPECS[symbol]
    notional = lots * spec["contract_size"] * price
    return notional * spec["margin_rate"]


def calculate_spread_cost(symbol, lots):
    spec = DERIV_SPECS[symbol]
    if "pip_value_per_lot" in spec:
        spread = spec["min_spread_pips"]
        return spread * spec["pip_value_per_lot"] * lots
    else:
        spread = spec["min_spread_points"]
        return spread * spec["point_value_per_lot"] * lots


def calculate_risk_per_trade(symbol, lots, atr):
    """Calculate risk per trade (1R = ATR)."""
    spec = DERIV_SPECS[symbol]
    if "pip_value_per_lot" in spec:
        # Forex: ATR in price, convert to pips
        atr_pips = atr / spec["pip_size"]
        return atr_pips * spec["pip_value_per_lot"] * lots
    else:
        # Gold: ATR in dollars/points
        atr_points = atr / spec["point_size"]
        return atr_points * spec["point_value_per_lot"] * lots


def calculate_position_size(symbol, account_equity, risk_percent, atr):
    """Calculate position size based on risk constraints."""
    spec = DERIV_SPECS[symbol]
    max_risk_amount = account_equity * risk_percent
    
    # Risk per lot (1R = ATR)
    if "pip_value_per_lot" in spec:
        atr_pips = atr / spec["pip_size"]
        risk_per_lot = atr_pips * spec["pip_value_per_lot"]
    else:
        atr_points = atr / spec["point_size"]
        risk_per_lot = atr_points * spec["point_value_per_lot"]
    
    if risk_per_lot <= 0:
        return 0.0
    
    lots = max_risk_amount / risk_per_lot
    lots = max(lots, spec["min_size"])
    lots = round(lots, 2)
    
    return lots


def test_account_size(account_equity, symbol, price, atr):
    """Test if account can trade this symbol."""
    spec = DERIV_SPECS[symbol]
    min_lots = spec["min_size"]
    
    # Minimum margin
    min_margin = calculate_margin(symbol, min_lots, price)
    
    # Spread cost
    spread_cost = calculate_spread_cost(symbol, min_lots)
    
    # Risk per trade at minimum size
    risk_per_trade = calculate_risk_per_trade(symbol, min_lots, atr)
    
    # Total cost to open minimum position
    total_cost = min_margin + spread_cost + risk_per_trade
    
    # Can account afford minimum position?
    can_trade = account_equity >= total_cost
    
    # Optimal position size (1% risk)
    optimal_lots = calculate_position_size(symbol, account_equity, STRATEGY["risk_per_trade"], atr)
    
    # Risk at optimal size
    optimal_risk = calculate_risk_per_trade(symbol, optimal_lots, atr)
    
    # Margin at optimal size
    optimal_margin = calculate_margin(symbol, optimal_lots, price)
    
    # Check if optimal size is above minimum
    optimal_viable = optimal_lots >= min_lots
    
    return {
        "account_equity": account_equity,
        "symbol": symbol,
        "can_trade": can_trade,
        "min_margin": round(min_margin, 2),
        "spread_cost": round(spread_cost, 2),
        "risk_per_trade_min": round(risk_per_trade, 2),
        "total_cost_min": round(total_cost, 2),
        "optimal_lots": optimal_lots,
        "optimal_risk": round(optimal_risk, 2),
        "optimal_margin": round(optimal_margin, 2),
        "optimal_viable": optimal_viable,
    }


def main():
    print("=" * 70)
    print("Flux Small-Account Feasibility Test — Phase 5")
    print("=" * 70)
    
    # Test account sizes
    usd_accounts = [1, 2, 5, 10, 20, 50, 100, 500, 1000]
    
    # NGN accounts (approximate exchange rate: 1 USD = 1,500 NGN)
    ngn_accounts = [2000, 5000, 10000, 20000, 50000, 100000]
    
    all_results = []
    
    print("\n--- USD Accounts ---")
    for account in usd_accounts:
        for symbol in ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "XAUUSD"]:
            data = TEST_DATA[symbol]
            result = test_account_size(account, symbol, data["price"], data["atr"])
            all_results.append(result)
            
            if symbol == "EURUSD":  # Print first symbol as representative
                status = "CAN TRADE" if result["can_trade"] else "CANNOT TRADE"
                print(f"\n${account} account:")
                print(f"  {symbol}: {status}")
                print(f"    Min margin: ${result['min_margin']}")
                print(f"    Spread cost: ${result['spread_cost']}")
                print(f"    Risk/trade (min): ${result['risk_per_trade_min']}")
                print(f"    Total cost: ${result['total_cost_min']}")
                print(f"    Optimal lots: {result['optimal_lots']}")
                print(f"    Optimal risk: ${result['optimal_risk']}")
                print(f"    Optimal viable: {result['optimal_viable']}")
    
    print("\n--- NGN Accounts ---")
    for account_ngn in ngn_accounts:
        account_usd = account_ngn / 1500.0  # Approximate
        for symbol in ["EURUSD", "XAUUSD"]:
            data = TEST_DATA[symbol]
            result = test_account_size(account_usd, symbol, data["price"], data["atr"])
            all_results.append(result)
            
            if symbol == "EURUSD":
                status = "CAN TRADE" if result["can_trade"] else "CANNOT TRADE"
                print(f"\n₦{account_ngn} (~${account_usd:.2f}) account:")
                print(f"  {symbol}: {status}")
                print(f"    Min margin: ${result['min_margin']}")
                print(f"    Optimal lots: {result['optimal_lots']}")
                print(f"    Optimal risk: ${result['optimal_risk']}")
    
    # Summary
    print("\n" + "=" * 70)
    print("FEASIBILITY SUMMARY")
    print("=" * 70)
    
    for account in usd_accounts:
        can_fx = any(r["can_trade"] for r in all_results if r["account_equity"] == account and r["symbol"] != "XAUUSD")
        can_gold = any(r["can_trade"] for r in all_results if r["account_equity"] == account and r["symbol"] == "XAUUSD")
        
        if can_fx and can_gold:
            status = "FX + GOLD"
        elif can_fx:
            status = "FX ONLY"
        else:
            status = "CANNOT TRADE"
        
        print(f"  ${account}: {status}")
    
    # Save results
    Path("models/small_account_feasibility.json").write_text(json.dumps({
        "test_date": "2026-09-20",
        "strategy": STRATEGY,
        "results": all_results,
    }, indent=2))
    print("\nResults saved to models/small_account_feasibility.json")
    print("\nDONE")


if __name__ == "__main__":
    main()
