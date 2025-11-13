#!/usr/bin/env python3
"""
Training script for RL trading agent.
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from training.trainer import train_from_config
from loguru import logger


def main():
    parser = argparse.ArgumentParser(description='Train RL trading agent')
    parser.add_argument(
        '--agent',
        type=str,
        choices=['sac', 'ddpg'],
        default='sac',
        help='Agent type'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config/agent_config.yaml',
        help='Path to agent config'
    )
    parser.add_argument(
        '--training-config',
        type=str,
        default='config/training_config.yaml',
        help='Path to training config'
    )
    parser.add_argument(
        '--cloudwatch',
        action='store_true',
        help='Enable CloudWatch monitoring'
    )
    parser.add_argument(
        '--s3',
        action='store_true',
        help='Enable S3 model storage'
    )
    parser.add_argument(
        '--log-level',
        type=str,
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='Logging level'
    )

    args = parser.parse_args()

    # Configure logging
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level=args.log_level
    )
    logger.add(
        "logs/training_{time}.log",
        rotation="100 MB",
        level="DEBUG"
    )

    logger.info("=" * 50)
    logger.info("Starting RL Trading Agent Training")
    logger.info("=" * 50)
    logger.info(f"Agent: {args.agent}")
    logger.info(f"CloudWatch: {args.cloudwatch}")
    logger.info(f"S3: {args.s3}")

    try:
        results = train_from_config(
            agent_config_path=args.config,
            training_config_path=args.training_config,
            use_cloudwatch=args.cloudwatch,
            use_s3=args.s3,
        )

        logger.info("=" * 50)
        logger.info("Training Completed Successfully!")
        logger.info(f"Results: {results}")
        logger.info("=" * 50)

    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == '__main__':
    main()
