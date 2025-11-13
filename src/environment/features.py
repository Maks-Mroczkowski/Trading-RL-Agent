"""
Feature engineering for trading environment.
"""

import numpy as np
import pandas as pd
from typing import Dict, List
import pandas_ta as ta


class FeatureEngineer:
    """Feature engineering for market data."""

    def __init__(
        self,
        use_returns: bool = True,
        use_technical: bool = True,
        use_volume: bool = True,
        lookback_window: int = 20,
    ):
        """
        Initialize feature engineer.

        Args:
            use_returns: Whether to include return features
            use_technical: Whether to include technical indicators
            use_volume: Whether to include volume features
            lookback_window: Lookback window for features
        """
        self.use_returns = use_returns
        self.use_technical = use_technical
        self.use_volume = use_volume
        self.lookback_window = lookback_window

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer features from raw market data.

        Args:
            df: DataFrame with OHLCV data

        Returns:
            DataFrame with engineered features
        """
        df = df.copy()

        # Price features
        if self.use_returns:
            df['returns'] = df['close'].pct_change()
            df['log_returns'] = np.log(df['close'] / df['close'].shift(1))

            # Multi-period returns
            for period in [5, 10, 20]:
                df[f'returns_{period}d'] = df['close'].pct_change(period)

        # Technical indicators
        if self.use_technical:
            # Moving averages
            df['sma_20'] = ta.sma(df['close'], length=20)
            df['sma_50'] = ta.sma(df['close'], length=50)
            df['ema_12'] = ta.ema(df['close'], length=12)
            df['ema_26'] = ta.ema(df['close'], length=26)

            # RSI
            df['rsi'] = ta.rsi(df['close'], length=14)

            # MACD
            macd = ta.macd(df['close'])
            if macd is not None and not macd.empty:
                df['macd'] = macd['MACD_12_26_9']
                df['macd_signal'] = macd['MACDs_12_26_9']
                df['macd_hist'] = macd['MACDh_12_26_9']

            # Bollinger Bands
            bbands = ta.bbands(df['close'], length=20)
            if bbands is not None and not bbands.empty:
                df['bb_upper'] = bbands['BBU_20_2.0']
                df['bb_middle'] = bbands['BBM_20_2.0']
                df['bb_lower'] = bbands['BBL_20_2.0']
                df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']

            # ATR (volatility)
            df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=14)

            # Stochastic
            stoch = ta.stoch(df['high'], df['low'], df['close'])
            if stoch is not None and not stoch.empty:
                df['stoch_k'] = stoch['STOCHk_14_3_3']
                df['stoch_d'] = stoch['STOCHd_14_3_3']

            # Price momentum
            df['momentum'] = df['close'] - df['close'].shift(10)

            # Price position within daily range
            df['price_range_pos'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-10)

        # Volume features
        if self.use_volume:
            df['volume_sma'] = ta.sma(df['volume'], length=20)
            df['volume_ratio'] = df['volume'] / (df['volume_sma'] + 1e-10)

            # On-Balance Volume
            df['obv'] = ta.obv(df['close'], df['volume'])
            df['obv_sma'] = ta.sma(df['obv'], length=20)

        # Volatility features
        df['volatility'] = df['returns'].rolling(window=20).std()
        df['high_low_ratio'] = df['high'] / (df['low'] + 1e-10)

        # Normalize some features
        df = self._normalize_features(df)

        # Drop NaN values
        df = df.dropna()

        return df

    def _normalize_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize features to [0, 1] or standardize.

        Args:
            df: DataFrame with features

        Returns:
            DataFrame with normalized features
        """
        # RSI is already in [0, 100]
        if 'rsi' in df.columns:
            df['rsi'] = df['rsi'] / 100.0

        # Stochastic is already in [0, 100]
        if 'stoch_k' in df.columns:
            df['stoch_k'] = df['stoch_k'] / 100.0
        if 'stoch_d' in df.columns:
            df['stoch_d'] = df['stoch_d'] / 100.0

        return df

    def get_state_vector(
        self,
        df: pd.DataFrame,
        current_idx: int,
        portfolio_weights: Dict[str, float],
    ) -> np.ndarray:
        """
        Get state vector for RL agent.

        Args:
            df: DataFrame with features
            current_idx: Current index in dataframe
            portfolio_weights: Current portfolio weights

        Returns:
            State vector
        """
        # Get current features
        feature_cols = [col for col in df.columns if col not in ['open', 'high', 'low', 'close', 'volume']]
        features = df.iloc[current_idx][feature_cols].values

        # Add portfolio weights to state
        weights_array = np.array(list(portfolio_weights.values()))

        # Combine features and portfolio state
        state = np.concatenate([features, weights_array])

        return state.astype(np.float32)

    def get_feature_names(self) -> List[str]:
        """
        Get list of feature names.

        Returns:
            List of feature names
        """
        features = []

        if self.use_returns:
            features.extend(['returns', 'log_returns', 'returns_5d', 'returns_10d', 'returns_20d'])

        if self.use_technical:
            features.extend([
                'sma_20', 'sma_50', 'ema_12', 'ema_26',
                'rsi', 'macd', 'macd_signal', 'macd_hist',
                'bb_upper', 'bb_middle', 'bb_lower', 'bb_width',
                'atr', 'stoch_k', 'stoch_d',
                'momentum', 'price_range_pos'
            ])

        if self.use_volume:
            features.extend(['volume_sma', 'volume_ratio', 'obv', 'obv_sma'])

        features.extend(['volatility', 'high_low_ratio'])

        return features


def create_lagged_features(df: pd.DataFrame, columns: List[str], lags: List[int]) -> pd.DataFrame:
    """
    Create lagged features.

    Args:
        df: DataFrame
        columns: Columns to create lags for
        lags: List of lag periods

    Returns:
        DataFrame with lagged features
    """
    df = df.copy()

    for col in columns:
        for lag in lags:
            df[f'{col}_lag{lag}'] = df[col].shift(lag)

    return df


def create_rolling_features(df: pd.DataFrame, columns: List[str], windows: List[int]) -> pd.DataFrame:
    """
    Create rolling window features.

    Args:
        df: DataFrame
        columns: Columns to create rolling features for
        windows: List of window sizes

    Returns:
        DataFrame with rolling features
    """
    df = df.copy()

    for col in columns:
        for window in windows:
            df[f'{col}_rolling_mean_{window}'] = df[col].rolling(window).mean()
            df[f'{col}_rolling_std_{window}'] = df[col].rolling(window).std()
            df[f'{col}_rolling_min_{window}'] = df[col].rolling(window).min()
            df[f'{col}_rolling_max_{window}'] = df[col].rolling(window).max()

    return df
