"""
Trading environment for RL agent.
"""

import gymnasium as gym
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List
from .portfolio import Portfolio
from .features import FeatureEngineer


class TradingEnvironment(gym.Env):
    """Custom trading environment for RL."""

    def __init__(
        self,
        data: Dict[str, pd.DataFrame],
        initial_capital: float = 100000.0,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
        max_position_size: float = 0.2,
        reward_scaling: float = 1.0,
        lookback_window: int = 20,
        max_drawdown: float = 0.2,
        stop_loss: float = 0.05,
    ):
        """
        Initialize trading environment.

        Args:
            data: Dictionary of symbol -> DataFrame with OHLCV data
            initial_capital: Starting capital
            transaction_cost: Transaction cost as fraction
            slippage: Slippage as fraction
            max_position_size: Maximum position size as fraction
            reward_scaling: Scaling factor for rewards
            lookback_window: Lookback window for features
            max_drawdown: Maximum allowed drawdown before stopping
            stop_loss: Stop loss threshold
        """
        super().__init__()

        self.data = data
        self.symbols = list(data.keys())
        self.num_assets = len(self.symbols)

        self.initial_capital = initial_capital
        self.reward_scaling = reward_scaling
        self.lookback_window = lookback_window
        self.max_drawdown = max_drawdown
        self.stop_loss = stop_loss

        # Initialize portfolio
        self.portfolio = Portfolio(
            initial_capital=initial_capital,
            transaction_cost=transaction_cost,
            slippage=slippage,
            max_position_size=max_position_size,
        )

        # Initialize feature engineer
        self.feature_engineer = FeatureEngineer(lookback_window=lookback_window)

        # Process data and engineer features
        self.processed_data = {}
        for symbol, df in data.items():
            self.processed_data[symbol] = self.feature_engineer.engineer_features(df)

        # Find common date range
        self._align_data()

        # Get feature dimension
        sample_features = self.feature_engineer.get_feature_names()
        self.feature_dim = len(sample_features)

        # Define action and observation spaces
        # Actions: continuous weights for each asset [-1, 1]
        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.num_assets,),
            dtype=np.float32
        )

        # Observations: features + portfolio weights
        obs_dim = self.feature_dim * self.num_assets + self.num_assets + 1  # +1 for cash ratio
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32
        )

        self.current_step = 0
        self.max_steps = len(self.dates) - 1

    def _align_data(self):
        """Align data across all symbols to common dates."""
        # Find common dates
        date_indices = [set(df.index) for df in self.processed_data.values()]
        common_dates = sorted(list(set.intersection(*date_indices)))

        # Filter data to common dates
        for symbol in self.symbols:
            self.processed_data[symbol] = self.processed_data[symbol].loc[common_dates]

        self.dates = common_dates

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
        """
        Reset environment to initial state.

        Args:
            seed: Random seed

        Returns:
            observation: Initial observation
            info: Additional info
        """
        super().reset(seed=seed)

        self.current_step = 0
        self.portfolio.reset()

        observation = self._get_observation()
        info = self._get_info()

        return observation, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in environment.

        Args:
            action: Action to take (portfolio weights)

        Returns:
            observation: Next observation
            reward: Reward for this step
            terminated: Whether episode ended
            truncated: Whether episode was truncated
            info: Additional info
        """
        # Get current prices
        current_date = self.dates[self.current_step]
        prices = self._get_prices(current_date)

        # Record portfolio value before action
        prev_value = self.portfolio.get_portfolio_value(prices)

        # Convert action to portfolio weights
        action = np.clip(action, -1.0, 1.0)
        # Normalize to sum to 1
        action_sum = np.sum(np.abs(action))
        if action_sum > 0:
            weights = action / action_sum
        else:
            weights = np.zeros_like(action)

        action_dict = {symbol: weight for symbol, weight in zip(self.symbols, weights)}

        # Execute trades
        cost, trades = self.portfolio.execute_trades(
            action_dict,
            prices,
            timestamp=str(current_date)
        )

        # Move to next step
        self.current_step += 1

        # Get new portfolio value
        if self.current_step < len(self.dates):
            next_date = self.dates[self.current_step]
            next_prices = self._get_prices(next_date)
            new_value = self.portfolio.get_portfolio_value(next_prices)
        else:
            new_value = self.portfolio.get_portfolio_value(prices)

        # Calculate reward (return - transaction costs)
        if prev_value > 0:
            raw_return = (new_value - prev_value) / prev_value
            reward = raw_return - (cost / prev_value)
        else:
            reward = 0.0

        reward *= self.reward_scaling

        # Check if episode should terminate
        terminated = False
        truncated = False

        # Check max steps
        if self.current_step >= self.max_steps:
            truncated = True

        # Check drawdown
        if self.portfolio.get_max_drawdown() > self.max_drawdown:
            terminated = True
            reward -= 10.0  # Penalty for excessive drawdown

        # Check if portfolio value dropped too much
        if new_value < self.initial_capital * (1 - self.stop_loss):
            terminated = True
            reward -= 5.0  # Penalty for hitting stop loss

        # Get next observation
        observation = self._get_observation() if not (terminated or truncated) else np.zeros(self.observation_space.shape)
        info = self._get_info()

        return observation, reward, terminated, truncated, info

    def _get_observation(self) -> np.ndarray:
        """
        Get current observation.

        Returns:
            Observation vector
        """
        current_date = self.dates[self.current_step]
        prices = self._get_prices(current_date)

        # Get features for each asset
        features = []
        for symbol in self.symbols:
            df = self.processed_data[symbol]
            date_idx = df.index.get_loc(current_date)

            feature_cols = self.feature_engineer.get_feature_names()
            asset_features = df.iloc[date_idx][feature_cols].values
            features.extend(asset_features)

        # Get current portfolio weights
        weights = self.portfolio.get_weights(prices)
        weight_vector = [weights.get(symbol, 0.0) for symbol in self.symbols]

        # Add cash ratio
        portfolio_value = self.portfolio.get_portfolio_value(prices)
        cash_ratio = self.portfolio.cash / portfolio_value if portfolio_value > 0 else 1.0

        # Combine all features
        observation = np.concatenate([
            np.array(features, dtype=np.float32),
            np.array(weight_vector, dtype=np.float32),
            np.array([cash_ratio], dtype=np.float32)
        ])

        return observation

    def _get_prices(self, date) -> Dict[str, float]:
        """
        Get prices for all symbols at given date.

        Args:
            date: Date to get prices for

        Returns:
            Dictionary of symbol -> price
        """
        prices = {}
        for symbol in self.symbols:
            df = self.processed_data[symbol]
            prices[symbol] = df.loc[date, 'close']

        return prices

    def _get_info(self) -> Dict:
        """
        Get additional info about current state.

        Returns:
            Info dictionary
        """
        if self.current_step < len(self.dates):
            current_date = self.dates[self.current_step]
            prices = self._get_prices(current_date)
            portfolio_value = self.portfolio.get_portfolio_value(prices)
        else:
            portfolio_value = self.portfolio.cash

        info = {
            'step': self.current_step,
            'portfolio_value': portfolio_value,
            'cash': self.portfolio.cash,
            'positions': self.portfolio.positions.copy(),
            'total_return': self.portfolio.get_total_return(),
            'sharpe_ratio': self.portfolio.get_sharpe_ratio(),
            'max_drawdown': self.portfolio.get_max_drawdown(),
        }

        return info

    def render(self):
        """Render environment (not implemented)."""
        pass

    def close(self):
        """Close environment."""
        pass


def create_trading_env(
    symbols: List[str],
    start_date: str,
    end_date: str,
    **kwargs
) -> TradingEnvironment:
    """
    Create trading environment with data loading.

    Args:
        symbols: List of symbols to trade
        start_date: Start date for data
        end_date: End date for data
        **kwargs: Additional arguments for TradingEnvironment

    Returns:
        TradingEnvironment instance
    """
    import yfinance as yf

    # Download data
    data = {}
    for symbol in symbols:
        ticker = yf.Ticker(symbol)
        df = ticker.history(start=start_date, end=end_date)

        # Rename columns to lowercase
        df.columns = df.columns.str.lower()

        data[symbol] = df

    return TradingEnvironment(data=data, **kwargs)
