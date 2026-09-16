#!/usr/bin/env python3
"""Paper-trading simulation for EXP-011.

Strategy: Naive Momentum 1H
- If previous 1H bar closed up → BUY at open of next bar
- If previous 1H bar closed down → SELL at open of next bar
- Exit at open of bar after entry (1-bar hold)

Models:
- Realistic spread/slippage
- Order/fill simulation
- Position tracking
- P&L calculation
- Drawdown monitoring
"""
import json
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path


class OrderType(Enum):
    MARKET = "market"


class OrderStatus(Enum):
    PENDING = "pending"
    FILLED = "filled"
    REJECTED = "rejected"


class Side(Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass
class Order:
    id: str
    symbol: str
    side: Side
    size: float
    type: OrderType
    status: OrderStatus = OrderStatus.PENDING
    created_at: datetime = field(default_factory=datetime.utcnow)
    filled_at: datetime = None
    filled_price: float = None
    slippage: float = 0.0
    spread_cost: float = 0.0


@dataclass
class Position:
    symbol: str
    side: Side
    size: float
    entry_price: float
    entry_time: datetime
    unrealized_pnl: float = 0.0


@dataclass
class Trade:
    entry_order: Order
    exit_order: Order = None
    entry_time: datetime = None
    exit_time: datetime = None
    pnl: float = 0.0
    holding_bars: int = 0


class PaperExchange:
    """Simulated exchange with realistic execution modeling."""

    def __init__(self, spread: float = 0.0002, slippage: float = 0.0001):
        self.spread = spread
        self.slippage = slippage
        self.positions: dict[str, Position] = {}
        self.orders: list[Order] = []
        self.trades: list[Trade] = []
        self.balance: float = 100000.0
        self.equity_curve: list[tuple[datetime, float]] = []
        self.current_trade: Trade = None

    def place_order(self, order: Order, current_price: float) -> Order:
        """Simulate order placement with realistic fill modeling."""
        if order.side == Side.BUY:
            fill_price = current_price + self.slippage + self.spread / 2
        else:
            fill_price = current_price - self.slippage - self.spread / 2

        order.filled_price = fill_price
        order.filled_at = datetime.utcnow()
        order.status = OrderStatus.FILLED
        order.slippage = self.slippage
        order.spread_cost = self.spread

        self._update_position(order)
        self.orders.append(order)
        return order

    def _update_position(self, order: Order):
        """Update position after order fill."""
        symbol = order.symbol

        if symbol in self.positions:
            pos = self.positions[symbol]

            if pos.side == order.side:
                # Adding to position
                total_size = pos.size + order.size
                avg_price = (pos.entry_price * pos.size + order.filled_price * order.size) / total_size
                pos.size = total_size
                pos.entry_price = avg_price
            else:
                # Closing position
                if pos.side == Side.BUY:
                    pnl = (order.filled_price - pos.entry_price) * pos.size
                else:
                    pnl = (pos.entry_price - order.filled_price) * pos.size

                self.balance += pnl

                # Record trade
                if self.current_trade:
                    self.current_trade.exit_order = order
                    self.current_trade.exit_time = order.filled_at
                    self.current_trade.pnl = pnl
                    self.trades.append(self.current_trade)
                    self.current_trade = None

                del self.positions[symbol]
        else:
            # New position
            self.positions[symbol] = Position(
                symbol=symbol,
                side=order.side,
                size=order.size,
                entry_price=order.filled_price,
                entry_time=order.filled_at,
            )

            # Start tracking trade
            self.current_trade = Trade(
                entry_order=order,
                entry_time=order.filled_at,
            )

    def update_market(self, symbol: str, price: float, timestamp: datetime):
        """Update market prices and track equity."""
        if symbol in self.positions:
            pos = self.positions[symbol]
            if pos.side == Side.BUY:
                pos.unrealized_pnl = (price - pos.entry_price) * pos.size
            else:
                pos.unrealized_pnl = (pos.entry_price - price) * pos.size

        total_equity = self.balance
        for pos in self.positions.values():
            total_equity += pos.unrealized_pnl

        self.equity_curve.append((timestamp, total_equity))

    def get_stats(self) -> dict:
        """Get trading statistics."""
        if not self.equity_curve:
            return {}

        equities = [e[1] for e in self.equity_curve]
        returns = [(equities[i] - equities[i-1]) / equities[i-1] for i in range(1, len(equities))]

        total_return = (equities[-1] - equities[0]) / equities[0]
        max_dd = self._max_drawdown(equities)

        winning_trades = [t for t in self.trades if t.pnl > 0]
        losing_trades = [t for t in self.trades if t.pnl <= 0]

        return {
            "total_return": total_return,
            "max_drawdown": max_dd,
            "total_trades": len(self.trades),
            "winning_trades": len(winning_trades),
            "losing_trades": len(losing_trades),
            "win_rate": len(winning_trades) / len(self.trades) if self.trades else 0,
            "avg_pnl": sum(t.pnl for t in self.trades) / len(self.trades) if self.trades else 0,
            "final_equity": equities[-1],
        }

    def _max_drawdown(self, equities: list[float]) -> float:
        """Calculate maximum drawdown."""
        peak = equities[0]
        max_dd = 0.0

        for eq in equities:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak
            if dd > max_dd:
                max_dd = dd

        return max_dd


def run_paper_trading_simulation():
    """Run paper-trading simulation for EXP-011."""
    print("=" * 70)
    print("PAPER-TRADING SIMULATION: EXP-011 Naive Momentum 1H")
    print("=" * 70)

    # Initialize
    exchange = PaperExchange(spread=0.0002, slippage=0.0001)

    # Load and resample data
    data_file = Path("data/FX_DATA/PARQUET/EURUSD.parquet")
    if not data_file.exists():
        print(f"Data file not found: {data_file}")
        return

    import pandas as pd
    df = pd.read_parquet(data_file)

    # Resample to 1H
    df_1h = df.resample("1h").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna()

    # Filter to OOS period
    df_1h = df_1h[df_1h.index >= "2019-01-01"]
    df_1h = df_1h[df_1h.index <= "2024-12-31"]

    print(f"Loaded {len(df_1h)} 1H bars from {df_1h.index[0]} to {df_1h.index[-1]}")

    # Process bars
    prev_direction = None
    entry_price = None
    entry_time = None

    for idx, row in df_1h.iterrows():
        timestamp = idx
        open_price = row["open"]
        close_price = row["close"]

        # EXP-011 signal: previous bar direction
        if prev_direction is not None:
            # Check if we have an open position to close
            if "EURUSD" in exchange.positions:
                pos = exchange.positions["EURUSD"]

                # Exit at open of bar after entry
                if entry_time is not None and timestamp > entry_time:
                    exit_side = Side.SELL if pos.side == Side.BUY else Side.BUY
                    exit_order = Order(
                        id=f"exit_{timestamp.isoformat()}",
                        symbol="EURUSD",
                        side=exit_side,
                        size=pos.size,
                        type=OrderType.MARKET,
                    )
                    exchange.place_order(exit_order, open_price)

            # Enter new position
            if "EURUSD" not in exchange.positions:
                side = Side.BUY if prev_direction > 0 else Side.SELL
                entry_order = Order(
                    id=f"entry_{timestamp.isoformat()}",
                    symbol="EURUSD",
                    side=side,
                    size=1.0,
                    type=OrderType.MARKET,
                )
                exchange.place_order(entry_order, open_price)
                entry_price = open_price
                entry_time = timestamp

        # Update direction for next bar
        prev_direction = 1 if close_price > open_price else -1

        # Update market
        exchange.update_market("EURUSD", close_price, timestamp)

    # Close any remaining position
    if "EURUSD" in exchange.positions:
        pos = exchange.positions["EURUSD"]
        exit_side = Side.SELL if pos.side == Side.BUY else Side.BUY
        exit_order = Order(
            id=f"exit_final",
            symbol="EURUSD",
            side=exit_side,
            size=pos.size,
            type=OrderType.MARKET,
        )
        exchange.place_order(exit_order, df_1h.iloc[-1]["close"])

    # Report
    stats = exchange.get_stats()
    print("\n" + "=" * 70)
    print("PAPER-TRADING RESULTS")
    print("=" * 70)
    print(f"Total Return: {stats['total_return']:.4f}")
    print(f"Max Drawdown: {stats['max_drawdown']:.4f}")
    print(f"Total Trades: {stats['total_trades']}")
    print(f"Win Rate: {stats['win_rate']:.4f}")
    print(f"Avg P&L: {stats['avg_pnl']:.6f}")
    print(f"Final Equity: {stats['final_equity']:.2f}")

    # Save results
    results = {
        "timestamp": datetime.utcnow().isoformat(),
        "strategy": "EXP-011",
        "symbol": "EURUSD",
        "period": "2019-01-01 to 2024-12-31",
        "spread": exchange.spread,
        "slippage": exchange.slippage,
        "stats": stats,
    }

    output_file = Path("models/paper_trading_results.json")
    output_file.parent.mkdir(exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    run_paper_trading_simulation()
