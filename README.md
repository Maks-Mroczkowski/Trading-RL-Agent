# RL-Powered Auto-Trading System

A sophisticated reinforcement learning trading agent built with JAX and deployed on AWS infrastructure for automated portfolio management.

## Overview

This project implements a deep reinforcement learning agent using DDPG (Deep Deterministic Policy Gradient) and SAC (Soft Actor-Critic) algorithms to optimize trading decisions and portfolio returns. The system leverages JAX for high-performance gradient-based training with GPU acceleration.

## Architecture

### Core Components

1. **RL Agent** (`src/agents/`)
   - DDPG and SAC implementations in JAX
   - Custom neural network architectures for actor and critic
   - Experience replay buffer for training stability

2. **Trading Environment** (`src/environment/`)
   - Custom Gym-compatible trading environment
   - Portfolio management logic with transaction costs
   - Market data processing and feature engineering

3. **AWS Data Pipeline**
   - **Kinesis**: Real-time streaming market data ingestion
   - **Lambda**: Serverless data processing and transformation
   - **S3**: Persistent storage for historical data and model artifacts
   - **CloudWatch**: Real-time monitoring and logging

4. **Training Pipeline** (`src/training/`)
   - JAX-optimized training loops
   - Distributed training support
   - Hyperparameter optimization

5. **CI/CD Pipeline** (`.github/workflows/`)
   - Automated model retraining on new data
   - Backtesting and validation
   - Safe deployment to sandbox environment

## Features

- **High-Performance Training**: JAX-based neural networks with GPU/TPU support
- **Real-Time Data Streaming**: Live market data via AWS Kinesis
- **Automated Retraining**: CI/CD pipelines for continuous model updates
- **Risk Management**: Portfolio constraints and position sizing
- **Comprehensive Monitoring**: CloudWatch dashboards and alerts
- **Backtesting Framework**: Historical validation before deployment

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd Trading_Agent

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install AWS CLI (if not already installed)
pip install awscli
aws configure
```

## Project Structure

```
Trading_Agent/
├── src/
│   ├── agents/
│   │   ├── ddpg.py          # DDPG agent implementation
│   │   ├── sac.py           # SAC agent implementation
│   │   ├── networks.py      # JAX neural network architectures
│   │   └── replay_buffer.py # Experience replay buffer
│   ├── environment/
│   │   ├── trading_env.py   # Trading environment
│   │   ├── portfolio.py     # Portfolio management
│   │   └── features.py      # Feature engineering
│   ├── data/
│   │   ├── stream_processor.py  # Market data streaming
│   │   ├── data_loader.py       # Historical data loading
│   │   └── preprocessor.py      # Data preprocessing
│   ├── training/
│   │   ├── trainer.py       # Training orchestration
│   │   ├── evaluator.py     # Model evaluation
│   │   └── config.py        # Training configuration
│   ├── aws/
│   │   ├── lambda/          # AWS Lambda functions
│   │   ├── kinesis_client.py # Kinesis integration
│   │   ├── s3_manager.py    # S3 operations
│   │   └── cloudwatch.py    # Monitoring setup
│   └── utils/
│       ├── metrics.py       # Performance metrics
│       └── logger.py        # Logging utilities
├── tests/
│   ├── test_agents.py
│   ├── test_environment.py
│   └── test_pipeline.py
├── config/
│   ├── agent_config.yaml
│   ├── training_config.yaml
│   └── aws_config.yaml
├── scripts/
│   ├── train.py             # Training script
│   ├── backtest.py          # Backtesting script
│   ├── deploy.py            # Deployment script
│   └── setup_aws.py         # AWS infrastructure setup
├── infrastructure/
│   ├── cloudformation/      # AWS CloudFormation templates
│   └── terraform/           # Terraform configurations
├── .github/
│   └── workflows/
│       ├── train.yml        # Training pipeline
│       └── deploy.yml       # Deployment pipeline
├── requirements.txt
├── setup.py
└── README.md
```

## Usage

### Training a Model

```bash
# Train DDPG agent
python scripts/train.py --agent ddpg --config config/agent_config.yaml

# Train SAC agent
python scripts/train.py --agent sac --config config/agent_config.yaml
```

### Backtesting

```bash
python scripts/backtest.py --model-path models/best_model.pkl --start-date 2023-01-01 --end-date 2023-12-31
```

### Deployment

```bash
# Deploy to sandbox environment
python scripts/deploy.py --environment sandbox --model-path models/best_model.pkl
```

## AWS Infrastructure Setup

1. **Configure AWS Credentials**:
   ```bash
   aws configure
   ```

2. **Deploy Infrastructure**:
   ```bash
   python scripts/setup_aws.py
   ```

3. **Start Data Streaming**:
   ```bash
   python src/data/stream_processor.py
   ```

## Monitoring

Access CloudWatch dashboards:
- **Trading Performance**: Real-time P&L, Sharpe ratio, drawdown
- **Model Metrics**: Action distributions, Q-values, loss curves
- **System Health**: Lambda execution times, Kinesis throughput

## Skills Demonstrated

- **Deep Reinforcement Learning**: DDPG and SAC for continuous action spaces
- **JAX Framework**: High-performance neural networks with automatic differentiation
- **AWS Cloud Services**: Kinesis, Lambda, S3, CloudWatch
- **MLOps**: CI/CD pipelines for model retraining and deployment
- **Financial Engineering**: Portfolio optimization, risk management
- **Software Engineering**: Clean architecture, testing, documentation

## Performance Metrics

- **Sharpe Ratio**: Portfolio risk-adjusted returns
- **Maximum Drawdown**: Worst peak-to-trough decline
- **Win Rate**: Percentage of profitable trades
- **Annual Return**: Annualized portfolio performance

## Safety Features

- **Position Limits**: Maximum position size constraints
- **Stop-Loss**: Automatic risk management
- **Sandbox Testing**: Safe environment for strategy validation
- **Gradual Rollout**: Phased deployment with monitoring

## Future Enhancements

- Multi-asset portfolio optimization
- Integration with additional data sources
- Advanced risk models
- A/B testing framework for strategy comparison

## License

MIT License

## Contact

[Your Name]
[Your Email]
[LinkedIn Profile]
