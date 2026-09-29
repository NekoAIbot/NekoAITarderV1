#!/usr/bin/env python3
"""Flux Risk Engine — Phase 11.

Position sizing, exposure limits, and account constraint enforcement.
All position sizes derived from account equity, never fixed dollar amounts.
"""
import json
from pathlib import Path

# Deriv specifications
DERIV_SPECS = {
    "EURUSD": {"contract_size": 100000, "min_size": 0.01, "pip_size": 0.0001, "pip_value_per_lot": 10.0, "margin_rate": 0.001, "min_spread_pips": 0.44, "max_leverage": 1000},
    "GBPUSD": {"contract_size": 100000, "min_size": 0.01, "pip_size": 0.0001, "pip_value_per_lot": 10.0, "margin_rate": 0.001, "min_spread_pips": 1.4, "max_leverage": 1000},
    "AUDUSD": {"contract_size": 100000, "min_size": 0.01, "pip_size": 0.0001, "pip_value_per_lot": 10.0, "margin_rate": 0.001, "min_spread_pips": 0.16, "max_leverage": 1000},
    "USDCHF": {"contract_size": 100000, "min_size": 0.01, "pip_size": 0.0001, "pip_value_per_lot": 10.0, "margin_rate": 0.001, "min_spread_pips": 0.5, "max_leverage": 1000},
    "XAUUSD": {"contract_size": 100, "min_size": 0.01, "point_size": 0.01, "point_value_per_lot": 1.0, "margin_rate": 0.0013, "min_spread_points": 0.16, "max_leverage": 800},
}

# Risk limits
RISK_LIMITS = {
    "max_risk_per_trade": 0.01,  # 1% of equity
    "max_daily_loss": 0.03,  # 3% of equity
    "max_weekly_loss": 0.05,  # 5% of equity
    "max_exposure": 0.25,  # 25% of equity in margin
    "max_simultaneous_positions": 3,
    "max_leverage": 1000,
}


def calculate_position_size(symbol, account_equity, stop_distance, price):
    """
    Calculate position size from account equity.
    
    Formula: lots = (equity * risk_percent) / (stop_distance * value_per_lot)
    """
    spec = DERIV_SPECS[symbol]
    max_risk_amount = account_equity * RISK_LIMITS["max_risk_per_trade"]
    
    if "pip_value_per_lot" in spec:
        # Forex: stop distance in pips
        risk_per_lot = stop_distance * spec["pip_value_per_lot"]
    else:
        # Gold: stop distance in points
        risk_per_lot = stop_distance * spec["point_value_per_lot"]
    
    if risk_per_lot <= 0:
        return 0.0, "Invalid stop distance"
    
    lots = max_risk_amount / risk_per_lot
    lots = max(lots, spec["min_size"])
    lots = round(lots, 2)
    
    # Check margin constraint
    notional = lots * spec["contract_size"] * price
    margin = notional * spec["margin_rate"]
    max_margin = account_equity * RISK_LIMITS["max_exposure"]
    
    if margin > max_margin:
        # Reduce lots to fit margin constraint
        max_lots = max_margin / (spec["contract_size"] * price * spec["margin_rate"])
        lots = max(max_lots, spec["min_size"])
        lots = round(lots, 2)
    
    return lots, "OK"


def check_risk_limits(symbol, lots, account_equity, current_positions, daily_pnl, weekly_pnl):
    """
    Check all risk limits before allowing a trade.
    
    Returns: (allowed: bool, reason: str)
    """
    spec = DERIV_SPECS[symbol]
    
    # Check simultaneous positions
    if len(current_positions) >= RISK_LIMITS["max_simultaneous_positions"]:
        return False, f"Max simultaneous positions ({RISK_LIMITS['max_simultaneous_positions']}) reached"
    
    # Check daily loss limit
    if daily_pnl < -account_equity * RISK_LIMITS["max_daily_loss"]:
        return False, f"Daily loss limit exceeded ({RISK_LIMITS['max_daily_loss']*100}%)"
    
    # Check weekly loss limit
    if weekly_pnl < -account_equity * RISK_LIMITS["max_weekly_loss"]:
        return False, f"Weekly loss limit exceeded ({RISK_LIMITS['max_weekly_loss']*100}%)"
    
    # Check margin
    notional = lots * spec["contract_size"] * 1.0  # Price not needed for margin check
    margin = notional * spec["margin_rate"]
    total_margin = sum(p["margin"] for p in current_positions) + margin
    max_margin = account_equity * RISK_LIMITS["max_exposure"]
    
    if total_margin > max_margin:
        return False, f"Max exposure limit exceeded ({RISK_LIMITS['max_exposure']*100}%)"
    
    return True, "OK"


def check_account_viability(symbol, account_equity, price, atr):
    """
    Check if account can physically trade this symbol.
    
    Returns: (viable: bool, reason: str, details: dict)
    """
    spec = DERIV_SPECS[symbol]
    min_lots = spec["min_size"]
    
    # Minimum margin
    min_margin = min_lots * spec["contract_size"] * price * spec["margin_rate"]
    
    # Spread cost
    if "pip_value_per_lot" in spec:
        spread_cost = spec["min_spread_pips"] * spec["pip_value_per_lot"] * min_lots
    else:
        spread_cost = spec["min_spread_points"] * spec["point_value_per_lot"] * min_lots
    
    # Risk per trade at minimum size
    if "pip_value_per_lot" in spec:
        atr_pips = atr / spec["pip_size"]
        risk_per_trade = atr_pips * spec["pip_value_per_lot"] * min_lots
    else:
        atr_points = atr / spec["point_size"]
        risk_per_trade = atr_points * spec["point_value_per_lot"] * min_lots
    
    total_cost = min_margin + spread_cost + risk_per_trade
    
    if account_equity < total_cost:
        return False, f"Account too small for required risk constraint", {
            "account_equity": account_equity,
            "min_margin": round(min_margin, 2),
            "spread_cost": round(spread_cost, 2),
            "risk_per_trade": round(risk_per_trade, 2),
            "total_cost": round(total_cost, 2),
            "shortfall": round(total_cost - account_equity, 2),
        }
    
    return True, "OK", {
        "account_equity": account_equity,
        "min_margin": round(min_margin, 2),
        "spread_cost": round(spread_cost, 2),
        "risk_per_trade": round(risk_per_trade, 2),
        "total_cost": round(total_cost, 2),
    }


def main():
    print("=" * 70)
    print("Flux Risk Engine — Phase 11")
    print("=" * 70)
    
    # Test account viability
    test_accounts = [1, 2, 5, 10, 20, 50, 100, 500, 1000]
    test_prices = {"EURUSD": 1.0850, "XAUUSD": 2650.00}
    test_atr = {"EURUSD": 0.0035, "XAUUSD": 25.00}
    
    print("\n--- Account Viability ---")
    for account in test_accounts:
        for symbol in ["EURUSD", "XAUUSD"]:
            viable, reason, details = check_account_viability(symbol, account, test_prices[symbol], test_atr[symbol])
            status = "VIABLE" if viable else "NOT VIABLE"
            if symbol == "EURUSD":
                print(f"\n${account}: {status}")
                if not viable:
                    print(f"  Reason: {reason}")
                    print(f"  Shortfall: ${details.get('shortfall', 0)}")
    
    # Test position sizing
    print("\n--- Position Sizing (1% risk) ---")
    for account in [50, 100, 500, 1000]:
        for symbol in ["EURUSD", "XAUUSD"]:
            price = test_prices[symbol]
            atr = test_atr[symbol]
            lots, reason = calculate_position_size(symbol, account, atr, price)
            if symbol == "EURUSD":
                print(f"${account} {symbol}: {lots} lots ({reason})")
    
    # Save risk engine config
    Path("models/risk_engine_config.json").write_text(json.dumps({
        "risk_limits": RISK_LIMITS,
        "deriv_specs": DERIV_SPECS,
    }, indent=2))
    print("\nRisk engine config saved to models/risk_engine_config.json")
    print("\nDONE")


if __name__ == "__main__":
    main()
