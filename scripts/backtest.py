#!/usr/bin/env python3
"""
Backtesting script for RL trading agent.
"""

import sys
import argparse
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from agents import SACAgent, DDPGAgent
from environment import create_trading_env
from loguru import logger


class Backtester:
    """Backtest trading agent."""

    def __init__(self, agent, env):
        """
        Initialize backtester.

        Args:
            agent: Trained RL agent
            env: Trading environment
        """
        self.agent = agent
        self.env = env

    def run_backtest(self, deterministic: bool = True) -> Dict:
        """
        Run backtest.

        Args:
            deterministic: Use deterministic policy

        Returns:
            Backtest results
        """
        logger.info("Running backtest...")

        state, info = self.env.reset()
        done = False

        portfolio_values = []
        returns = []
        actions_history = []
        positions_history = []

        while not done:
            # Select action
            action = self.agent.select_action(state, deterministic=deterministic)

            # Take step
            state, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            # Record metrics
            portfolio_values.append(info['portfolio_value'])
            if len(portfolio_values) > 1:
                ret = (portfolio_values[-1] - portfolio_values[-2]) / portfolio_values[-2]
                returns.append(ret)

            actions_history.append(action)
            positions_history.append(info['positions'].copy())

        # Calculate metrics
        results = {
            'portfolio_values': portfolio_values,
            'returns': returns,
            'actions': actions_history,
            'positions': positions_history,
            'final_value': info['portfolio_value'],
            'total_return': info['total_return'],
            'sharpe_ratio': info['sharpe_ratio'],
            'max_drawdown': info['max_drawdown'],
            'num_trades': len([p for p in positions_history if p]),
        }

        # Additional metrics
        if len(returns) > 0:
            returns_arr = np.array(returns)
            results['volatility'] = float(np.std(returns_arr) * np.sqrt(252))
            results['sortino_ratio'] = self._calculate_sortino(returns_arr)
            results['calmar_ratio'] = results['total_return'] / results['max_drawdown'] if results['max_drawdown'] > 0 else 0

        logger.info("Backtest completed")
        logger.info(f"Total Return: {results['total_return']:.2%}")
        logger.info(f"Sharpe Ratio: {results['sharpe_ratio']:.2f}")
        logger.info(f"Max Drawdown: {results['max_drawdown']:.2%}")
        logger.info(f"Final Value: ${results['final_value']:.2f}")

        return results

    def _calculate_sortino(self, returns: np.ndarray, target: float = 0.0) -> float:
        """Calculate Sortino ratio."""
        excess_returns = returns - target
        downside_returns = excess_returns[excess_returns < 0]

        if len(downside_returns) == 0:
            return 0.0

        downside_std = np.std(downside_returns)
        if downside_std == 0:
            return 0.0

        return float(np.mean(excess_returns) / downside_std * np.sqrt(252))

    def plot_results(self, results: Dict, save_path: str = None):
        """
        Plot backtest results.

        Args:
            results: Backtest results
            save_path: Path to save plots
        """
        fig, axes = plt.subplots(3, 1, figsize=(14, 10))

        # Portfolio value
        axes[0].plot(results['portfolio_values'], label='Portfolio Value', linewidth=2)
        axes[0].axhline(y=self.env.initial_capital, color='r', linestyle='--', label='Initial Capital')
        axes[0].set_title('Portfolio Value Over Time', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Value ($)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Returns distribution
        if len(results['returns']) > 0:
            axes[1].hist(results['returns'], bins=50, alpha=0.7, edgecolor='black')
            axes[1].axvline(x=0, color='r', linestyle='--')
            axes[1].set_title('Returns Distribution', fontsize=14, fontweight='bold')
            axes[1].set_xlabel('Return')
            axes[1].set_ylabel('Frequency')
            axes[1].grid(True, alpha=0.3)

        # Cumulative returns
        cumulative_returns = np.cumprod(1 + np.array(results['returns']))
        axes[2].plot(cumulative_returns, label='Strategy', linewidth=2)
        axes[2].set_title('Cumulative Returns', fontsize=14, fontweight='bold')
        axes[2].set_ylabel('Cumulative Return')
        axes[2].set_xlabel('Time Step')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved plots to {save_path}")

        plt.show()

    def generate_report(self, results: Dict, save_path: str = None) -> pd.DataFrame:
        """
        Generate backtest report.

        Args:
            results: Backtest results
            save_path: Path to save report

        Returns:
            Report DataFrame
        """
        report_data = {
            'Metric': [
                'Total Return',
                'Sharpe Ratio',
                'Sortino Ratio',
                'Max Drawdown',
                'Volatility',
                'Calmar Ratio',
                'Final Portfolio Value',
                'Number of Trades',
            ],
            'Value': [
                f"{results['total_return']:.2%}",
                f"{results['sharpe_ratio']:.2f}",
                f"{results.get('sortino_ratio', 0):.2f}",
                f"{results['max_drawdown']:.2%}",
                f"{results.get('volatility', 0):.2%}",
                f"{results.get('calmar_ratio', 0):.2f}",
                f"${results['final_value']:.2f}",
                f"{results['num_trades']}",
            ]
        }

        report_df = pd.DataFrame(report_data)

        if save_path:
            report_df.to_csv(save_path, index=False)
            logger.info(f"Saved report to {save_path}")

        return report_df


def main():
    parser = argparse.ArgumentParser(description='Backtest RL trading agent')
    parser.add_argument('--model-path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--agent-type', type=str, choices=['sac', 'ddpg'], default='sac')
    parser.add_argument('--config', type=str, default='config/training_config.yaml')
    parser.add_argument('--start-date', type=str, default='2023-01-01')
    parser.add_argument('--end-date', type=str, default='2023-12-31')
    parser.add_argument('--save-dir', type=str, default='backtest_results')
    parser.add_argument('--plot', action='store_true', help='Generate plots')

    args = parser.parse_args()

    # Configure logging
    logger.remove()
    logger.add(sys.stderr, level="INFO")

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Create environment
    logger.info("Creating environment...")
    env = create_trading_env(
        symbols=config['data']['symbols'],
        start_date=args.start_date,
        end_date=args.end_date,
        initial_capital=config['environment']['initial_capital'],
        transaction_cost=config['environment']['transaction_cost'],
        max_position_size=config['environment']['max_position_size'],
    )

    # Create agent
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    if args.agent_type == 'sac':
        agent = SACAgent(state_dim=state_dim, action_dim=action_dim)
    else:
        agent = DDPGAgent(state_dim=state_dim, action_dim=action_dim)

    # Load model
    logger.info(f"Loading model from {args.model_path}")
    agent.load(args.model_path)

    # Run backtest
    backtester = Backtester(agent, env)
    results = backtester.run_backtest()

    # Generate report
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_path = save_dir / f'backtest_report_{timestamp}.csv'

    report = backtester.generate_report(results, save_path=str(report_path))
    print("\n" + "=" * 50)
    print("BACKTEST REPORT")
    print("=" * 50)
    print(report.to_string(index=False))
    print("=" * 50)

    # Generate plots
    if args.plot:
        plot_path = save_dir / f'backtest_plots_{timestamp}.png'
        backtester.plot_results(results, save_path=str(plot_path))


if __name__ == '__main__':
    main()
