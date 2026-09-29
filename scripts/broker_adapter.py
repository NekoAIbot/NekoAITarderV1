#!/usr/bin/env python3
"""Flux Broker Adapter Abstraction — Phase 14.

Generic broker interface. Deriv is one adapter, not the architecture.
Each adapter reports its own constraints.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, List, Dict, Any


@dataclass
class AccountConstraints:
    """Account-level constraints reported by a broker."""
    min_deposit: float
    min_withdrawal: float
    max_leverage: float
    account_currencies: List[str]
    supports_demo: bool
    supports_live: bool


@dataclass
class InstrumentConstraints:
    """Instrument-level constraints reported by a broker."""
    symbol: str
    contract_size: float
    min_size: float
    max_size: float
    size_step: float
    min_spread: float
    max_spread: float
    commission: float
    tick_size: float
    tick_value: float
    margin_rate: float
    min_stop_distance: float
    max_stop_distance: float
    supported_order_types: List[str]
    trading_hours: str


@dataclass
class Quote:
    """Real-time quote from a broker."""
    symbol: str
    bid: float
    ask: float
    spread: float
    timestamp: str


@dataclass
class Position:
    """Open position at a broker."""
    position_id: str
    symbol: str
    direction: str
    size: float
    entry_price: float
    current_price: float
    stop_loss: Optional[float]
    take_profit: Optional[float]
    unrealized_pnl: float
    margin: float
    open_time: str


@dataclass
class Order:
    """Order at a broker."""
    order_id: str
    symbol: str
    direction: str
    size: float
    order_type: str
    entry_price: Optional[float]
    stop_loss: Optional[float]
    take_profit: Optional[float]
    status: str
    filled_price: Optional[float]
    filled_size: float
    commission: float
    timestamp: str


class BrokerAdapter(ABC):
    """
    Abstract broker adapter interface.
    
    All broker-specific logic is encapsulated in adapters.
    Flux core never contains hardcoded broker assumptions.
    """
    
    @abstractmethod
    def connect(self, credentials: dict) -> bool:
        """Connect to the broker."""
        pass
    
    @abstractmethod
    def disconnect(self) -> bool:
        """Disconnect from the broker."""
        pass
    
    @abstractmethod
    def is_connected(self) -> bool:
        """Check connection status."""
        pass
    
    @abstractmethod
    def get_account_constraints(self) -> AccountConstraints:
        """Get account-level constraints."""
        pass
    
    @abstractmethod
    def get_instrument_constraints(self, symbol: str) -> InstrumentConstraints:
        """Get instrument-level constraints."""
        pass
    
    @abstractmethod
    def get_quote(self, symbol: str) -> Quote:
        """Get real-time quote."""
        pass
    
    @abstractmethod
    def get_balance(self) -> float:
        """Get account balance."""
        pass
    
    @abstractmethod
    def get_equity(self) -> float:
        """Get account equity."""
        pass
    
    @abstractmethod
    def get_margin(self) -> float:
        """Get used margin."""
        pass
    
    @abstractmethod
    def get_positions(self) -> List[Position]:
        """Get open positions."""
        pass
    
    @abstractmethod
    def get_orders(self) -> List[Order]:
        """Get pending orders."""
        pass
    
    @abstractmethod
    def place_order(
        self,
        symbol: str,
        direction: str,
        size: float,
        order_type: str = "MARKET",
        entry_price: Optional[float] = None,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
    ) -> Order:
        """Place an order."""
        pass
    
    @abstractmethod
    def modify_order(
        self,
        order_id: str,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
    ) -> bool:
        """Modify an existing order."""
        pass
    
    @abstractmethod
    def close_position(self, position_id: str) -> bool:
        """Close an open position."""
        pass
    
    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order."""
        pass
    
    @abstractmethod
    def reconcile(self) -> Dict[str, Any]:
        """Reconcile local state with broker state."""
        pass
    
    @abstractmethod
    def get_transaction_history(self, limit: int = 100) -> List[Dict]:
        """Get transaction history."""
        pass


class MockBrokerAdapter(BrokerAdapter):
    """
    Mock broker adapter for testing.
    Simulates a broker with configurable constraints.
    """
    
    def __init__(self, constraints: dict = None):
        self.connected = False
        self.constraints = constraints or {}
        self.balance = 10000.0
        self.equity = 10000.0
        self.margin = 0.0
        self.positions = []
        self.orders = []
        self.transactions = []
    
    def connect(self, credentials: dict) -> bool:
        self.connected = True
        return True
    
    def disconnect(self) -> bool:
        self.connected = False
        return True
    
    def is_connected(self) -> bool:
        return self.connected
    
    def get_account_constraints(self) -> AccountConstraints:
        return AccountConstraints(
            min_deposit=self.constraints.get("min_deposit", 5.0),
            min_withdrawal=self.constraints.get("min_withdrawal", 5.0),
            max_leverage=self.constraints.get("max_leverage", 1000.0),
            account_currencies=["USD", "EUR", "GBP"],
            supports_demo=True,
            supports_live=True,
        )
    
    def get_instrument_constraints(self, symbol: str) -> InstrumentConstraints:
        # Return mock constraints
        return InstrumentConstraints(
            symbol=symbol,
            contract_size=100000.0,
            min_size=0.01,
            max_size=100.0,
            size_step=0.01,
            min_spread=0.0001,
            max_spread=0.001,
            commission=0.0,
            tick_size=0.0001,
            tick_value=10.0,
            margin_rate=0.001,
            min_stop_distance=0.0001,
            max_stop_distance=1.0,
            supported_order_types=["MARKET", "LIMIT", "STOP"],
            trading_hours="Sun 22:10 - Fri 20:45 GMT",
        )
    
    def get_quote(self, symbol: str) -> Quote:
        return Quote(
            symbol=symbol,
            bid=1.0850,
            ask=1.0852,
            spread=0.0002,
            timestamp="2026-09-20T15:00:00Z",
        )
    
    def get_balance(self) -> float:
        return self.balance
    
    def get_equity(self) -> float:
        return self.equity
    
    def get_margin(self) -> float:
        return self.margin
    
    def get_positions(self) -> List[Position]:
        return self.positions
    
    def get_orders(self) -> List[Order]:
        return self.orders
    
    def place_order(
        self,
        symbol: str,
        direction: str,
        size: float,
        order_type: str = "MARKET",
        entry_price: Optional[float] = None,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
    ) -> Order:
        order = Order(
            order_id=f"mock_{len(self.orders)}",
            symbol=symbol,
            direction=direction,
            size=size,
            order_type=order_type,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            status="FILLED",
            filled_price=entry_price or 1.0850,
            filled_size=size,
            commission=0.0,
            timestamp="2026-09-20T15:00:00Z",
        )
        self.orders.append(order)
        return order
    
    def modify_order(self, order_id: str, stop_loss: Optional[float] = None, take_profit: Optional[float] = None) -> bool:
        return True
    
    def close_position(self, position_id: str) -> bool:
        return True
    
    def cancel_order(self, order_id: str) -> bool:
        return True
    
    def reconcile(self) -> Dict[str, Any]:
        return {
            "positions_match": True,
            "orders_match": True,
            "balance_match": True,
        }
    
    def get_transaction_history(self, limit: int = 100) -> List[Dict]:
        return self.transactions


def main():
    print("=" * 60)
    print("Flux Broker Adapter Abstraction — Phase 14")
    print("=" * 60)
    
    # Test mock adapter
    adapter = MockBrokerAdapter()
    
    print("\n--- Mock Broker Adapter ---")
    print(f"Connected: {adapter.connect({})}")
    
    constraints = adapter.get_account_constraints()
    print(f"Min deposit: ${constraints.min_deposit}")
    print(f"Max leverage: {constraints.max_leverage}")
    
    instrument = adapter.get_instrument_constraints("EURUSD")
    print(f"EURUSD min size: {instrument.min_size}")
    print(f"EURUSD contract size: {instrument.contract_size}")
    
    quote = adapter.get_quote("EURUSD")
    print(f"EURUSD quote: bid={quote.bid}, ask={quote.ask}")
    
    order = adapter.place_order("EURUSD", "LONG", 0.01)
    print(f"Placed order: {order.order_id}")
    
    print("\nDONE")


if __name__ == "__main__":
    main()
