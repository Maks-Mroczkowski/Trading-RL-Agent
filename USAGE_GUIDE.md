# RL Trading Agent - Usage Guide

This guide will walk you through setting up and running the RL-powered auto-trading system.

## Prerequisites

- Python 3.9+
- AWS Account with appropriate permissions
- Git

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd Trading_Agent

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. AWS Configuration

```bash
# Configure AWS credentials
aws configure

# Set up AWS infrastructure
python scripts/setup_aws.py
```

### 3. Environment Configuration

```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your settings
nano .env
```

## Training the Agent

### Basic Training

```bash
# Train SAC agent
python scripts/train.py --agent sac --config config/agent_config.yaml

# Train DDPG agent
python scripts/train.py --agent ddpg --config config/agent_config.yaml
```

### Training with AWS Integration

```bash
# Train with CloudWatch monitoring and S3 storage
python scripts/train.py \
  --agent sac \
  --cloudwatch \
  --s3
```

### Configuration

Edit `config/training_config.yaml` to customize:
- Training duration
- Data symbols and date ranges
- Environment parameters (initial capital, transaction costs)
- Logging and checkpoint settings

Edit `config/agent_config.yaml` to customize:
- Agent type (SAC or DDPG)
- Network architecture
- Learning rates
- Hyperparameters

## Backtesting

### Run Backtest

```bash
python scripts/backtest.py \
  --model-path models/best_model.pkl \
  --agent-type sac \
  --start-date 2023-01-01 \
  --end-date 2023-12-31 \
  --plot
```

This will:
1. Load the trained model
2. Run it on historical data
3. Generate performance metrics
4. Create visualization plots
5. Save results to `backtest_results/`

### Interpreting Results

The backtest report includes:
- **Total Return**: Overall portfolio return
- **Sharpe Ratio**: Risk-adjusted return (higher is better)
- **Max Drawdown**: Largest peak-to-trough decline
- **Volatility**: Portfolio return volatility
- **Number of Trades**: Total trades executed

## AWS Data Pipeline

### Start Market Data Streaming

```bash
# Producer mode - stream market data to Kinesis
python src/data/stream_processor.py \
  --stream-name market-data-stream \
  --symbols AAPL MSFT GOOGL AMZN TSLA \
  --interval 60 \
  --mode producer
```

### Consume Market Data

```bash
# Consumer mode - process data from Kinesis
python src/data/stream_processor.py \
  --stream-name market-data-stream \
  --mode consumer
```

## Deployment

### Deploy to Sandbox

```bash
python scripts/deploy.py \
  --model-path models/best_model.pkl \
  --environment sandbox \
  --version v1.0
```

### Deploy via CI/CD

The project includes GitHub Actions workflows for automated deployment:

1. **Automatic Retraining** (`.github/workflows/train.yml`)
   - Triggers daily at 2 AM UTC
   - Downloads latest data
   - Trains model
   - Validates performance
   - Deploys if improved

2. **Manual Deployment** (`.github/workflows/deploy.yml`)
   - Manually trigger deployment
   - Choose environment (sandbox/production)
   - Specify model version

## Monitoring

### CloudWatch Dashboards

Access CloudWatch console to view:
- **TradingPerformance** dashboard: Portfolio metrics
- **SystemHealth** dashboard: Infrastructure metrics

### Key Metrics

- `PortfolioValue`: Current portfolio value
- `DailyReturn`: Daily return percentage
- `SharpeRatio`: Risk-adjusted return
- `Drawdown`: Current drawdown
- `ActorLoss`: Actor network loss
- `CriticLoss`: Critic network loss

### CloudWatch Alarms

Configured alarms:
- High Lambda errors
- Low portfolio value
- High drawdown

## Development Workflow

### 1. Research Phase

```bash
# Experiment with hyperparameters locally
python scripts/train.py --agent sac

# Run quick backtests
python scripts/backtest.py --model-path models/experiment_model.pkl
```

### 2. Validation Phase

```bash
# Run comprehensive backtest
python scripts/backtest.py \
  --model-path models/best_model.pkl \
  --start-date 2023-01-01 \
  --end-date 2023-12-31 \
  --plot

# Check performance thresholds
# Ensure Sharpe > 0.5 and Drawdown < 25%
```

### 3. Deployment Phase

```bash
# Deploy to sandbox first
python scripts/deploy.py --environment sandbox --model-path models/best_model.pkl

# Monitor for 24 hours

# If stable, deploy to production
python scripts/deploy.py --environment production --model-path models/best_model.pkl
```

## Troubleshooting

### Common Issues

**1. Out of Memory During Training**
```bash
# Reduce batch size in config/agent_config.yaml
batch_size: 128  # Instead of 256
```

**2. Slow Training**
```bash
# Enable GPU support
pip install --upgrade jax[cuda11_pip] -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
```

**3. AWS Permissions Error**
```bash
# Ensure IAM role has necessary permissions
aws iam get-role --role-name trading-agent-lambda-role
```

**4. Data Download Fails**
```bash
# Check internet connection
# Verify Yahoo Finance is accessible
# Use alternative data source
```

### Logs

Check logs in:
- `logs/training_*.log` - Training logs
- `logs/deployment_*.log` - Deployment logs
- CloudWatch Logs - Production logs

## Best Practices

### 1. Model Training
- Start with short training runs to validate setup
- Use warmup steps for exploration
- Monitor training metrics closely
- Save checkpoints frequently

### 2. Hyperparameter Tuning
- Change one parameter at a time
- Document all experiments
- Use grid search for systematic exploration
- Focus on learning rates and network architecture

### 3. Risk Management
- Always test in sandbox first
- Set appropriate position limits
- Monitor drawdown continuously
- Have stop-loss mechanisms

### 4. Production Deployment
- Run extensive backtests first
- Start with small capital allocation
- Monitor CloudWatch dashboards
- Have rollback plan ready

## Advanced Usage

### Custom Feature Engineering

Edit `src/environment/features.py` to add custom indicators:

```python
def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
    # Add your custom features
    df['custom_indicator'] = ...
    return df
```

### Custom Reward Function

Modify `src/environment/trading_env.py`:

```python
def step(self, action):
    # Custom reward calculation
    reward = custom_reward_function(prev_value, new_value, positions)
    return observation, reward, terminated, truncated, info
```

### Multi-Asset Portfolio

Extend `config/training_config.yaml`:

```yaml
data:
  symbols:
    - "AAPL"
    - "MSFT"
    - "GOOGL"
    - "AMZN"
    - "TSLA"
    - "SPY"
    - "QQQ"
    - "IWM"
```

## Performance Optimization

### JAX Compilation

JAX uses JIT compilation for speed. First run will be slow (compilation), subsequent runs will be fast.

### Distributed Training

For faster training, use multiple GPUs:

```yaml
# config/training_config.yaml
distributed:
  enabled: true
  num_devices: 4
  strategy: "data_parallel"
```

### Batch Size Tuning

Larger batches = faster training but more memory:
- Start with batch_size: 256
- Increase to 512 or 1024 if memory allows
- Reduce to 128 if OOM errors occur

## Resources

- [JAX Documentation](https://jax.readthedocs.io/)
- [Flax Documentation](https://flax.readthedocs.io/)
- [AWS Kinesis Documentation](https://docs.aws.amazon.com/kinesis/)
- [Reinforcement Learning Papers](https://spinningup.openai.com/)

## Support

For issues or questions:
1. Check this guide
2. Review logs
3. Check AWS CloudWatch
4. Open GitHub issue

## Next Steps

1. **Experiment locally**: Train models with different hyperparameters
2. **Backtest thoroughly**: Validate on multiple time periods
3. **Deploy to sandbox**: Test in sandbox environment
4. **Monitor performance**: Use CloudWatch dashboards
5. **Iterate and improve**: Continuously refine the strategy
