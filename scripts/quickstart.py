#!/usr/bin/env python3
"""
Quick start example for RL trading agent.
This script demonstrates basic usage without AWS dependencies.
"""

import sys
from pathlib import Path
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from agents import SACAgent
from environment import create_trading_env
from loguru import logger


def main():
    """Run quick start example."""
    logger.info("=" * 60)
    logger.info("RL Trading Agent - Quick Start Example")
    logger.info("=" * 60)

    # Configuration
    symbols = ['AAPL', 'MSFT', 'GOOGL']
    start_date = '2023-01-01'
    end_date = '2023-06-30'
    initial_capital = 100000

    logger.info(f"Creating environment with {len(symbols)} assets...")
    logger.info(f"Period: {start_date} to {end_date}")

    try:
        # Create environment
        env = create_trading_env(
            symbols=symbols,
            start_date=start_date,
            end_date=end_date,
            initial_capital=initial_capital,
            transaction_cost=0.001,
            max_position_size=0.2,
        )

        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]

        logger.info(f"State dimension: {state_dim}")
        logger.info(f"Action dimension: {action_dim}")

        # Create agent
        logger.info("Initializing SAC agent...")
        agent = SACAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            actor_lr=3e-4,
            critic_lr=3e-4,
            gamma=0.99,
            hidden_dims=(256, 256),
        )

        # Training loop (mini version)
        logger.info("\nStarting training (100 steps demo)...")

        state, info = env.reset()
        episode_reward = 0
        step = 0

        for step in range(100):
            # Random action for demonstration
            if step < 50:
                action = env.action_space.sample()
            else:
                action = agent.select_action(state, deterministic=False)

            # Take step
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            episode_reward += reward

            if step % 20 == 0:
                logger.info(
                    f"Step {step}: Reward={reward:.4f}, "
                    f"Portfolio=${info['portfolio_value']:.2f}, "
                    f"Positions={len(info['positions'])}"
                )

            if done:
                logger.info(f"\nEpisode finished at step {step}")
                logger.info(f"Total Episode Reward: {episode_reward:.2f}")
                logger.info(f"Final Portfolio Value: ${info['portfolio_value']:.2f}")
                logger.info(f"Total Return: {info['total_return']:.2%}")
                logger.info(f"Sharpe Ratio: {info['sharpe_ratio']:.2f}")
                logger.info(f"Max Drawdown: {info['max_drawdown']:.2%}")
                break

            state = next_state

        logger.info("\n" + "=" * 60)
        logger.info("Quick start example completed!")
        logger.info("=" * 60)
        logger.info("\nNext steps:")
        logger.info("1. Run full training: python scripts/train.py --agent sac")
        logger.info("2. Backtest model: python scripts/backtest.py --model-path models/best_model.pkl")
        logger.info("3. Read USAGE_GUIDE.md for detailed instructions")

    except Exception as e:
        logger.error(f"Error during execution: {e}")
        raise


if __name__ == '__main__':
    # Configure logging
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO"
    )

    main()
