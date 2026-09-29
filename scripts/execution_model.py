#!/usr/bin/env python3
"""Flux Realistic Execution Model — Deriv CFD specifications.

Replaces research assumptions with actual broker constraints.
"""
import json
from pathlib import Path

# Deriv actual specifications (from compatibility audit)
DERIV_SPECS = {
    "EURUSD": {
        "contract_size": 100000,  # 100,000 EUR per 1.0 lot
        "min_size": 0.01,  # 0.01 lots = 1,000 EUR
        "min_spread_pips": 0.44,
        "max_leverage": 1000,
        "margin_rate": 0.001,  # 0.10%
        "pip_size": 0.0001,
        "pip_value_per_lot": 10.0,  # $10 per 1.0 lot
        "base_currency": "EUR",
        "quote_currency": "USD",
    },
    "GBPUSD": {
        "contract_size": 100000,
        "min_size": 0.01,
        "min_spread_pips": 1.4,
        "max_leverage": 1000,
        "margin_rate": 0.001,
        "pip_size": 0.0001,
        "pip_value_per_lot": 10.0,
        "base_currency": "GBP",
        "quote_currency": "USD",
    },
    "AUDUSD": {
        "contract_size": 100000,
        "min_size": 0.01,
        "min_spread_pips": 0.16,
        "max_leverage": 1000,
        "margin_rate": 0.001,
        "pip_size": 0.0001,
        "pip_value_per_lot": 10.0,
        "base_currency": "AUD",
        "quote_currency": "USD",
    },
    "USDCHF": {
        "contract_size": 100000,
        "min_size": 0.01,
        "min_spread_pips": 0.5,  # Estimated from Deriv specs
        "max_leverage": 1000,
        "margin_rate": 0.001,
        "pip_size": 0.0001,
        "pip_value_per_lot": 10.0,  # Approximate, depends on USDCHF rate
        "base_currency": "USD",
        "quote_currency": "CHF",
    },
    "XAUUSD": {
        "contract_size": 100,  # 100 troy ounces per 1.0 lot
        "min_size": 0.01,  # 0.01 lots = 1 ounce
        "min_spread_points": 0.16,  # 16 cents
        "max_leverage": 800,
        "margin_rate": 0.0013,  # 0.13%
        "point_size": 0.01,  # 1 cent
        "point_value_per_lot": 1.0,  # $1 per 1.0 lot per point
        "base_currency": "XAU",
        "quote_currency": "USD",
    },
}

# Research assumptions (for comparison)
RESEARCH_ASSUMPTIONS = {
    "EURUSD": {"spread": 0.0002, "slippage": 0.0001},
    "GBPUSD": {"spread": 0.0002, "slippage": 0.0001},
    "AUDUSD": {"spread": 0.0002, "slippage": 0.0001},
    "USDCHF": {"spread": 0.0002, "slippage": 0.0001},
    "XAUUSD": {"spread": 0.50, "slippage": 0.25},
}


def calculate_margin(symbol, lots, price):
    """Calculate required margin for a position."""
    spec = DERIV_SPECS[symbol]
    notional = lots * spec["contract_size"] * price
    margin = notional * spec["margin_rate"]
    return margin


def calculate_spread_cost(symbol, lots, current_spread=None):
    """Calculate spread cost in account currency."""
    spec = DERIV_SPECS[symbol]
    if current_spread is None:
        if "min_spread_pips" in spec:
            current_spread = spec["min_spread_pips"]
        else:
            current_spread = spec["min_spread_points"]
    
    if "pip_value_per_lot" in spec:
        # Forex: spread in pips
        spread_cost = current_spread * spec["pip_value_per_lot"] * lots
    else:
        # Gold: spread in points
        spread_cost = current_spread * spec["point_value_per_lot"] * lots
    
    return spread_cost


def calculate_pnl(symbol, lots, entry_price, exit_price, direction):
    """Calculate PnL for a trade."""
    spec = DERIV_SPECS[symbol]
    price_diff = exit_price - entry_price
    if direction == "SHORT":
        price_diff = -price_diff
    
    if "pip_value_per_lot" in spec:
        # Forex: price diff in pips
        pips = price_diff / spec["pip_size"]
        pnl = pips * spec["pip_value_per_lot"] * lots
    else:
        # Gold: price diff in points
        points = price_diff / spec["point_size"]
        pnl = points * spec["point_value_per_lot"] * lots
    
    return pnl


def calculate_position_size(symbol, account_equity, risk_percent, stop_distance, price):
    """Calculate position size based on risk constraints."""
    spec = DERIV_SPECS[symbol]
    max_risk_amount = account_equity * risk_percent
    
    if "pip_value_per_lot" in spec:
        # Forex: stop distance in pips
        risk_per_lot = stop_distance * spec["pip_value_per_lot"]
    else:
        # Gold: stop distance in points
        risk_per_lot = stop_distance * spec["point_value_per_lot"]
    
    if risk_per_lot <= 0:
        return 0.0
    
    lots = max_risk_amount / risk_per_lot
    lots = max(lots, spec["min_size"])  # Round up to minimum
    lots = round(lots, 2)  # Round to 2 decimal places
    
    return lots


def check_account_viability(symbol, account_equity, price, atr):
    """Check if account can trade this symbol."""
    spec = DERIV_SPECS[symbol]
    min_lots = spec["min_size"]
    
    # Margin for minimum position
    min_margin = calculate_margin(symbol, min_lots, price)
    
    # Spread cost for minimum position
    spread_cost = calculate_spread_cost(symbol, min_lots)
    
    # Risk per trade (1R = ATR)
    if "pip_value_per_lot" in spec:
        risk_per_trade = atr * spec["pip_value_per_lot"] * min_lots
    else:
        risk_per_trade = atr * spec["point_value_per_lot"] * min_lots
    
    # Check if account can afford minimum position
    can_trade = account_equity >= min_margin + spread_cost + risk_per_trade
    
    return {
        "can_trade": can_trade,
        "min_margin": min_margin,
        "spread_cost": spread_cost,
        "risk_per_trade": risk_per_trade,
        "min_lots": min_lots,
        "account_equity": account_equity,
    }


def main():
    print("=" * 70)
    print("Flux Realistic Execution Model — Deriv CFD Specifications")
    print("=" * 70)
    
    # Test with sample prices
    test_prices = {
        "EURUSD": 1.0850,
        "GBPUSD": 1.2650,
        "AUDUSD": 0.6550,
        "USDCHF": 0.8850,
        "XAUUSD": 2650.00,
    }
    
    test_atr = {
        "EURUSD": 0.0035,  # 35 pips
        "GBPUSD": 0.0045,  # 45 pips
        "AUDUSD": 0.0030,  # 30 pips
        "USDCHF": 0.0032,  # 32 pips
        "XAUUSD": 25.00,   # $25
    }
    
    print("\n--- Minimum Position Requirements ---")
    for symbol in DERIV_SPECS:
        price = test_prices[symbol]
        atr = test_atr[symbol]
        spec = DERIV_SPECS[symbol]
        
        min_margin = calculate_margin(symbol, spec["min_size"], price)
        spread_cost = calculate_spread_cost(symbol, spec["min_size"])
        
        if "pip_value_per_lot" in spec:
            risk_per_trade = atr * spec["pip_value_per_lot"] * spec["min_size"]
        else:
            risk_per_trade = atr * spec["point_value_per_lot"] * spec["min_size"]
        
        total_cost = min_margin + spread_cost + risk_per_trade
        
        print(f"\n{symbol}:")
        print(f"  Min lots: {spec['min_size']}")
        print(f"  Min margin: ${min_margin:.2f}")
        print(f"  Spread cost: ${spread_cost:.2f}")
        print(f"  Risk per trade (1R): ${risk_per_trade:.2f}")
        print(f"  Total cost: ${total_cost:.2f}")
    
    print("\n--- Account Viability Test ---")
    test_accounts = [1, 2, 5, 10, 20, 50, 100, 500, 1000]
    
    for account in test_accounts:
        print(f"\nAccount: ${account}")
        for symbol in ["EURUSD", "XAUUSD"]:
            price = test_prices[symbol]
            atr = test_atr[symbol]
            result = check_account_viability(symbol, account, price, atr)
            status = "CAN TRADE" if result["can_trade"] else "CANNOT TRADE"
            print(f"  {symbol}: {status} (margin=${result['min_margin']:.2f}, risk=${result['risk_per_trade']:.2f})")
    
    # Save execution model
    output = {
        "deriv_specs": DERIV_SPECS,
        "research_assumptions": RESEARCH_ASSUMPTIONS,
        "test_prices": test_prices,
        "test_atr": test_atr,
    }
    Path("models/execution_model.json").write_text(json.dumps(output, indent=2))
    print("\nExecution model saved to models/execution_model.json")
    print("\nDONE")


if __name__ == "__main__":
    main()
