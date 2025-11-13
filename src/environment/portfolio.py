"""
Portfolio management logic for trading environment.
"""

import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass


@dataclass
class PortfolioState:
    """Portfolio state information."""
    cash: float
    positions: Dict[str, float]  # Symbol -> quantity
    prices: Dict[str, float]  # Symbol -> current price
    portfolio_value: float
    timestamp: str


class Portfolio:
    """Portfolio manager for trading agent."""

    def __init__(
        self,
        initial_capital: float = 100000.0,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
        max_position_size: float = 0.2,
    ):
        """
        Initialize portfolio.

        Args:
            initial_capital: Initial cash amount
            transaction_cost: Transaction cost as fraction of trade value
            slippage: Slippage as fraction of price
            max_position_size: Maximum position size as fraction of portfolio
        """
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        self.max_position_size = max_position_size

        self.cash = initial_capital
        self.positions: Dict[str, float] = {}
        self.portfolio_history: List[PortfolioState] = []

    def reset(self):
        """Reset portfolio to initial state."""
        self.cash = self.initial_capital
        self.positions = {}
        self.portfolio_history = []

    def get_portfolio_value(self, prices: Dict[str, float]) -> float:
        """
        Calculate total portfolio value.

        Args:
            prices: Current prices for all symbols

        Returns:
            Total portfolio value
        """
        position_value = sum(
            self.positions.get(symbol, 0) * prices.get(symbol, 0)
            for symbol in self.positions
        )
        return self.cash + position_value

    def get_position_value(self, symbol: str, price: float) -> float:
        """
        Get value of position in symbol.

        Args:
            symbol: Asset symbol
            price: Current price

        Returns:
            Position value
        """
        return self.positions.get(symbol, 0) * price

    def execute_trades(
        self,
        actions: Dict[str, float],
        prices: Dict[str, float],
        timestamp: str = None,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Execute trades based on actions.

        Args:
            actions: Dictionary of symbol -> target weight
            prices: Current prices for all symbols
            timestamp: Current timestamp

        Returns:
            total_cost: Total transaction cost
            executed_trades: Dictionary of symbol -> shares traded
        """
        portfolio_value = self.get_portfolio_value(prices)
        executed_trades = {}
        total_cost = 0.0

        for symbol, target_weight in actions.items():
            # Clip target weight to maximum position size
            target_weight = np.clip(target_weight, -self.max_position_size, self.max_position_size)

            # Calculate target position value and shares
            target_value = target_weight * portfolio_value
            current_shares = self.positions.get(symbol, 0)
            current_price = prices.get(symbol, 0)

            if current_price == 0:
                continue

            target_shares = target_value / current_price
            shares_to_trade = target_shares - current_shares

            if abs(shares_to_trade) > 1e-6:  # Minimum trade threshold
                # Apply slippage
                execution_price = current_price * (1 + self.slippage * np.sign(shares_to_trade))

                # Calculate trade value and cost
                trade_value = abs(shares_to_trade * execution_price)
                cost = trade_value * self.transaction_cost

                # Check if we have enough cash for buys
                if shares_to_trade > 0:  # Buying
                    required_cash = trade_value + cost
                    if required_cash > self.cash:
                        # Scale down trade if not enough cash
                        shares_to_trade = (self.cash / (execution_price * (1 + self.transaction_cost)))
                        trade_value = shares_to_trade * execution_price
                        cost = trade_value * self.transaction_cost

                # Execute trade
                self.positions[symbol] = current_shares + shares_to_trade
                self.cash -= shares_to_trade * execution_price + cost

                executed_trades[symbol] = shares_to_trade
                total_cost += cost

                # Remove zero positions
                if abs(self.positions[symbol]) < 1e-6:
                    del self.positions[symbol]

        # Record portfolio state
        if timestamp:
            state = PortfolioState(
                cash=self.cash,
                positions=self.positions.copy(),
                prices=prices.copy(),
                portfolio_value=self.get_portfolio_value(prices),
                timestamp=timestamp,
            )
            self.portfolio_history.append(state)

        return total_cost, executed_trades

    def get_weights(self, prices: Dict[str, float]) -> Dict[str, float]:
        """
        Get current portfolio weights.

        Args:
            prices: Current prices

        Returns:
            Dictionary of symbol -> weight
        """
        portfolio_value = self.get_portfolio_value(prices)
        if portfolio_value == 0:
            return {}

        weights = {}
        for symbol, shares in self.positions.items():
            position_value = shares * prices.get(symbol, 0)
            weights[symbol] = position_value / portfolio_value

        return weights

    def get_returns(self) -> List[float]:
        """
        Calculate returns from portfolio history.

        Returns:
            List of returns
        """
        if len(self.portfolio_history) < 2:
            return []

        returns = []
        for i in range(1, len(self.portfolio_history)):
            prev_value = self.portfolio_history[i - 1].portfolio_value
            curr_value = self.portfolio_history[i].portfolio_value
            if prev_value > 0:
                returns.append((curr_value - prev_value) / prev_value)
            else:
                returns.append(0.0)

        return returns

    def get_sharpe_ratio(self, risk_free_rate: float = 0.0, annualization_factor: float = 252) -> float:
        """
        Calculate Sharpe ratio.

        Args:
            risk_free_rate: Risk-free rate (annualized)
            annualization_factor: Factor to annualize returns (252 for daily)

        Returns:
            Sharpe ratio
        """
        returns = np.array(self.get_returns())
        if len(returns) == 0:
            return 0.0

        excess_returns = returns - risk_free_rate / annualization_factor
        if np.std(returns) == 0:
            return 0.0

        sharpe = np.mean(excess_returns) / np.std(returns) * np.sqrt(annualization_factor)
        return float(sharpe)

    def get_max_drawdown(self) -> float:
        """
        Calculate maximum drawdown.

        Returns:
            Maximum drawdown as fraction
        """
        if len(self.portfolio_history) == 0:
            return 0.0

        values = [state.portfolio_value for state in self.portfolio_history]
        peak = values[0]
        max_dd = 0.0

        for value in values:
            if value > peak:
                peak = value
            dd = (peak - value) / peak if peak > 0 else 0.0
            max_dd = max(max_dd, dd)

        return max_dd

    def get_total_return(self) -> float:
        """
        Calculate total return.

        Returns:
            Total return as fraction
        """
        if len(self.portfolio_history) == 0:
            return 0.0

        final_value = self.portfolio_history[-1].portfolio_value
        return (final_value - self.initial_capital) / self.initial_capital

    def get_statistics(self) -> Dict[str, float]:
        """
        Get portfolio statistics.

        Returns:
            Dictionary of statistics
        """
        return {
            'total_return': self.get_total_return(),
            'sharpe_ratio': self.get_sharpe_ratio(),
            'max_drawdown': self.get_max_drawdown(),
            'final_value': self.portfolio_history[-1].portfolio_value if self.portfolio_history else self.initial_capital,
            'num_trades': len([s for s in self.portfolio_history if s.positions]),
        }
