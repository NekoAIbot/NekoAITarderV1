#!/usr/bin/env python3
"""Canonical execution model for Flux.

Defines the single source of truth for execution cost modeling.
All backtests and paper trading must use these exact semantics.

Execution Model:
- Bid = mid_price - spread/2
- Ask = mid_price + spread/2
- Slippage = additional cost per side
- Commission = percentage of notional (optional)

Entry (BUY): fill_price = ask + slippage = mid + spread/2 + slippage
Entry (SELL): fill_price = bid - slippage = mid - spread/2 - slippage
Exit (BUY): fill_price = bid - slippage = mid - spread/2 - slippage
Exit (SELL): fill_price = ask + slippage = mid + spread/2 + slippage

Round-trip cost = spread + 2 * slippage
"""
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Side(Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass(frozen=True)
class ExecutionModel:
    """Immutable execution cost model."""
    spread: float = 0.0002  # 2 pips for EURUSD
    slippage: float = 0.0001  # 1 pip slippage
    commission_pct: float = 0.0  # 0% commission (typical for FX)
    
    @property
    def one_way_cost(self) -> float:
        """Cost for one side (entry or exit)."""
        return self.spread / 2 + self.slippage
    
    @property
    def round_trip_cost(self) -> float:
        """Total cost for entry + exit."""
        return self.spread + 2 * self.slippage
    
    def get_fill_price(self, mid_price: float, side: Side, is_entry: bool) -> float:
        """Calculate fill price for an order.
        
        Args:
            mid_price: Current market mid price
            side: BUY or SELL
            is_entry: True for entry, False for exit
            
        Returns:
            Fill price
        """
        if side == Side.BUY:
            # Buying at ask + slippage
            return mid_price + self.spread / 2 + self.slippage
        else:
            # Selling at bid - slippage
            return mid_price - self.spread / 2 - self.slippage
    
    def calculate_pnl(self, entry_price: float, exit_price: float, 
                      side: Side, size: float) -> float:
        """Calculate P&L for a trade.
        
        Args:
            entry_price: Fill price at entry
            exit_price: Fill price at exit
            side: BUY or SELL
            size: Position size
            
        Returns:
            Net P&L (after all costs)
        """
        if side == Side.BUY:
            gross_pnl = (exit_price - entry_price) * size
        else:
            gross_pnl = (entry_price - exit_price) * size
        
        # Commission on notional value
        commission = (entry_price + exit_price) * size * self.commission_pct / 2
        
        return gross_pnl - commission
    
    def calculate_return(self, entry_price: float, exit_price: float,
                         side: Side) -> float:
        """Calculate percentage return for a trade.
        
        Args:
            entry_price: Fill price at entry
            exit_price: Fill price at exit
            side: BUY or SELL
            
        Returns:
            Percentage return (after all costs)
        """
        if side == Side.BUY:
            return (exit_price - entry_price) / entry_price
        else:
            return (entry_price - exit_price) / entry_price


# Default execution model for FX majors
DEFAULT_FX_EXECUTION = ExecutionModel(
    spread=0.0002,      # 2 pips
    slippage=0.0001,    # 1 pip
    commission_pct=0.0,  # 0% (typical for FX)
)


def test_execution_model():
    """Test the execution model with known values."""
    model = ExecutionModel(spread=0.0002, slippage=0.0001, commission_pct=0.0)
    
    # Test 1: Profitable long
    # Entry at 1.1000, exit at 1.1010
    entry = model.get_fill_price(1.1000, Side.BUY, is_entry=True)
    exit_ = model.get_fill_price(1.1010, Side.SELL, is_entry=False)  # SELL to close BUY
    pnl = model.calculate_pnl(entry, exit_, Side.BUY, 1.0)
    
    # Expected: entry = 1.1000 + 0.0001 + 0.0001 = 1.1002
    # Expected: exit = 1.1010 - 0.0001 - 0.0001 = 1.1008
    # Expected: pnl = (1.1008 - 1.1002) * 1.0 = 0.0006
    assert abs(entry - 1.1002) < 1e-10, f"Entry price wrong: {entry}"
    assert abs(exit_ - 1.1008) < 1e-10, f"Exit price wrong: {exit_}"
    assert abs(pnl - 0.0006) < 1e-10, f"P&L wrong: {pnl}"
    
    # Test 2: Losing long
    entry = model.get_fill_price(1.1000, Side.BUY, is_entry=True)
    exit_ = model.get_fill_price(1.0990, Side.SELL, is_entry=False)  # SELL to close BUY
    pnl = model.calculate_pnl(entry, exit_, Side.BUY, 1.0)
    
    # Expected: pnl = (1.0988 - 1.1002) * 1.0 = -0.0014
    assert abs(pnl - (-0.0014)) < 1e-10, f"P&L wrong: {pnl}"
    
    # Test 3: Profitable short
    entry = model.get_fill_price(1.1000, Side.SELL, is_entry=True)
    exit_ = model.get_fill_price(1.0990, Side.BUY, is_entry=False)  # BUY to close SELL
    pnl = model.calculate_pnl(entry, exit_, Side.SELL, 1.0)
    
    # Expected: entry = 1.1000 - 0.0001 - 0.0001 = 1.0998
    # Expected: exit = 1.0990 + 0.0001 + 0.0001 = 1.0992
    # Expected: pnl = (1.0998 - 1.0992) * 1.0 = 0.0006
    assert abs(pnl - 0.0006) < 1e-10, f"P&L wrong: {pnl}"
    
    # Test 4: Losing short
    entry = model.get_fill_price(1.1000, Side.SELL, is_entry=True)
    exit_ = model.get_fill_price(1.1010, Side.BUY, is_entry=False)  # BUY to close SELL
    pnl = model.calculate_pnl(entry, exit_, Side.SELL, 1.0)
    
    # Expected: pnl = (1.0998 - 1.1012) * 1.0 = -0.0014
    assert abs(pnl - (-0.0014)) < 1e-10, f"P&L wrong: {pnl}"
    
    # Test 5: Round-trip cost
    assert abs(model.round_trip_cost - 0.0004) < 1e-10, f"Round-trip cost wrong: {model.round_trip_cost}"
    
    print("All execution model tests passed!")


if __name__ == "__main__":
    test_execution_model()
