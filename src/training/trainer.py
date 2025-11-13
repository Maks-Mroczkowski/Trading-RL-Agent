"""
Training orchestration for RL agents.
"""

import jax
import numpy as np
from typing import Dict, Optional
from tqdm import tqdm
import yaml
from pathlib import Path
from loguru import logger

from ..agents import SACAgent, DDPGAgent, ReplayBuffer
from ..environment import TradingEnvironment, create_trading_env
from ..aws.cloudwatch import CloudWatchMonitor
from ..aws.s3_manager import S3Manager


class Trainer:
    """Trainer for RL trading agents."""

    def __init__(
        self,
        agent_config: Dict,
        training_config: Dict,
        env: TradingEnvironment,
        use_cloudwatch: bool = False,
        use_s3: bool = False,
    ):
        """
        Initialize trainer.

        Args:
            agent_config: Agent configuration
            training_config: Training configuration
            env: Trading environment
            use_cloudwatch: Whether to use CloudWatch monitoring
            use_s3: Whether to use S3 for model storage
        """
        self.agent_config = agent_config
        self.training_config = training_config
        self.env = env
        self.use_cloudwatch = use_cloudwatch
        self.use_s3 = use_s3

        # Initialize agent
        agent_type = agent_config['agent_type']
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]

        if agent_type == 'sac':
            config = agent_config['sac']
            self.agent = SACAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                **config
            )
        elif agent_type == 'ddpg':
            config = agent_config['ddpg']
            self.agent = DDPGAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                **config
            )
        else:
            raise ValueError(f"Unknown agent type: {agent_type}")

        # Initialize replay buffer
        buffer_config = agent_config.get('replay_buffer', {})
        self.replay_buffer = ReplayBuffer(
            state_dim=state_dim,
            action_dim=action_dim,
            capacity=buffer_config.get('capacity', 1000000),
        )

        # Initialize monitoring
        if use_cloudwatch:
            self.monitor = CloudWatchMonitor()
        else:
            self.monitor = None

        # Initialize S3
        if use_s3:
            self.s3_manager = S3Manager('trading-agent-data')
        else:
            self.s3_manager = None

        # Training state
        self.global_step = 0
        self.episode = 0
        self.best_sharpe = -np.inf

    def train(self):
        """Train agent."""
        config = self.training_config['training']
        num_train_steps = config['num_train_steps']
        warmup_steps = config['warmup_steps']
        eval_frequency = self.training_config['eval_frequency']
        save_frequency = self.training_config['save_frequency']

        logger.info(f"Starting training for {num_train_steps} steps")

        state, info = self.env.reset()
        episode_reward = 0
        episode_steps = 0

        pbar = tqdm(total=num_train_steps, desc="Training")

        while self.global_step < num_train_steps:
            # Select action
            if self.global_step < warmup_steps:
                # Random exploration during warmup
                action = self.env.action_space.sample()
            else:
                action = self.agent.select_action(state, deterministic=False)

            # Take step in environment
            next_state, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            # Store transition
            self.replay_buffer.add(state, action, reward, next_state, done)

            episode_reward += reward
            episode_steps += 1
            self.global_step += 1

            # Update agent
            if self.global_step > warmup_steps and len(self.replay_buffer) > config['batch_size']:
                batch = self.replay_buffer.sample(config['batch_size'])
                metrics = self.agent.update(batch)

                # Log metrics
                if self.global_step % 100 == 0:
                    pbar.set_postfix({
                        'episode': self.episode,
                        'reward': f"{episode_reward:.2f}",
                        'portfolio': f"${info['portfolio_value']:.0f}",
                        **{k: f"{v:.4f}" for k, v in metrics.items()}
                    })

                    if self.monitor:
                        self.monitor.put_model_metrics(
                            actor_loss=metrics.get('actor_loss', 0),
                            critic_loss=metrics.get('critic_loss', 0),
                            alpha=metrics.get('alpha', 0),
                            q_value=metrics.get('q1_mean', 0),
                        )

            # Handle episode end
            if done:
                logger.info(
                    f"Episode {self.episode} finished: "
                    f"Steps={episode_steps}, Reward={episode_reward:.2f}, "
                    f"Return={info['total_return']:.2%}, "
                    f"Sharpe={info['sharpe_ratio']:.2f}"
                )

                if self.monitor:
                    self.monitor.put_trading_metrics(
                        portfolio_value=info['portfolio_value'],
                        daily_return=info['total_return'] * 100,
                        sharpe_ratio=info['sharpe_ratio'],
                        drawdown=info['max_drawdown'] * 100,
                        num_positions=len(info['positions']),
                    )

                # Reset environment
                state, info = self.env.reset()
                episode_reward = 0
                episode_steps = 0
                self.episode += 1
            else:
                state = next_state

            # Evaluate
            if self.global_step % (eval_frequency * 1000) == 0:
                eval_metrics = self.evaluate()
                logger.info(f"Evaluation: {eval_metrics}")

                # Save best model
                if eval_metrics['sharpe_ratio'] > self.best_sharpe:
                    self.best_sharpe = eval_metrics['sharpe_ratio']
                    self.save_model('best_model.pkl')
                    logger.info(f"New best Sharpe ratio: {self.best_sharpe:.2f}")

            # Save checkpoint
            if self.global_step % (save_frequency * 1000) == 0:
                self.save_model(f'checkpoint_{self.global_step}.pkl')

            pbar.update(1)

        pbar.close()
        logger.info("Training completed")

        # Final save
        self.save_model('final_model.pkl')

        return {
            'total_episodes': self.episode,
            'best_sharpe': self.best_sharpe,
        }

    def evaluate(self, num_episodes: int = 10) -> Dict:
        """
        Evaluate agent.

        Args:
            num_episodes: Number of episodes to evaluate

        Returns:
            Evaluation metrics
        """
        logger.info(f"Evaluating for {num_episodes} episodes")

        episode_returns = []
        episode_sharpes = []
        episode_drawdowns = []

        for ep in range(num_episodes):
            state, info = self.env.reset()
            done = False

            while not done:
                action = self.agent.select_action(state, deterministic=True)
                state, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated

            episode_returns.append(info['total_return'])
            episode_sharpes.append(info['sharpe_ratio'])
            episode_drawdowns.append(info['max_drawdown'])

        metrics = {
            'mean_return': float(np.mean(episode_returns)),
            'std_return': float(np.std(episode_returns)),
            'sharpe_ratio': float(np.mean(episode_sharpes)),
            'max_drawdown': float(np.mean(episode_drawdowns)),
        }

        return metrics

    def save_model(self, filename: str):
        """
        Save model.

        Args:
            filename: Filename for model
        """
        save_dir = Path(self.training_config['checkpoint']['save_dir'])
        save_dir.mkdir(parents=True, exist_ok=True)

        filepath = save_dir / filename
        self.agent.save(str(filepath))

        logger.info(f"Saved model to {filepath}")

        # Upload to S3
        if self.s3_manager:
            s3_key = self.s3_manager.upload_model(
                str(filepath),
                model_name=self.agent_config['agent_type'],
            )
            logger.info(f"Uploaded model to S3: {s3_key}")

    def load_model(self, filename: str):
        """
        Load model.

        Args:
            filename: Filename for model
        """
        filepath = Path(self.training_config['checkpoint']['save_dir']) / filename
        self.agent.load(str(filepath))
        logger.info(f"Loaded model from {filepath}")


def train_from_config(
    agent_config_path: str,
    training_config_path: str,
    use_cloudwatch: bool = False,
    use_s3: bool = False,
):
    """
    Train agent from configuration files.

    Args:
        agent_config_path: Path to agent config
        training_config_path: Path to training config
        use_cloudwatch: Whether to use CloudWatch
        use_s3: Whether to use S3
    """
    # Load configs
    with open(agent_config_path, 'r') as f:
        agent_config = yaml.safe_load(f)

    with open(training_config_path, 'r') as f:
        training_config = yaml.safe_load(f)

    # Create environment
    logger.info("Creating environment")
    env = create_trading_env(
        symbols=training_config['data']['symbols'],
        start_date=training_config['data']['train_start_date'],
        end_date=training_config['data']['train_end_date'],
        initial_capital=training_config['environment']['initial_capital'],
        transaction_cost=training_config['environment']['transaction_cost'],
        max_position_size=training_config['environment']['max_position_size'],
    )

    # Create trainer
    trainer = Trainer(
        agent_config=agent_config,
        training_config=training_config,
        env=env,
        use_cloudwatch=use_cloudwatch,
        use_s3=use_s3,
    )

    # Train
    results = trainer.train()

    logger.info(f"Training results: {results}")

    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train RL trading agent')
    parser.add_argument('--agent-config', type=str, default='config/agent_config.yaml')
    parser.add_argument('--training-config', type=str, default='config/training_config.yaml')
    parser.add_argument('--cloudwatch', action='store_true')
    parser.add_argument('--s3', action='store_true')

    args = parser.parse_args()

    train_from_config(
        agent_config_path=args.agent_config,
        training_config_path=args.training_config,
        use_cloudwatch=args.cloudwatch,
        use_s3=args.s3,
    )
