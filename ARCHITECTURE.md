# System Architecture

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          RL Trading Agent System                         │
└─────────────────────────────────────────────────────────────────────────┘

┌──────────────────────┐         ┌──────────────────────┐
│   Market Data APIs   │         │   GitHub Actions     │
│  (Yahoo Finance,     │         │    (CI/CD)           │
│   Alpha Vantage)     │         └──────────────────────┘
└──────────┬───────────┘                     │
           │                                 │
           │                                 ├─ Scheduled Training
           │                                 ├─ Validation
           ▼                                 └─ Deployment
┌─────────────────────────────────────────────────────────────────────────┐
│                         AWS Infrastructure                               │
│                                                                          │
│  ┌─────────────┐      ┌──────────────┐      ┌────────────────┐        │
│  │   Kinesis   │─────▶│   Lambda     │─────▶│   S3 Bucket    │        │
│  │   Stream    │      │  Functions   │      │  - Raw Data    │        │
│  │             │      │              │      │  - Processed   │        │
│  └─────────────┘      └──────┬───────┘      │  - Models      │        │
│                              │              │  - Results     │        │
│                              │              └────────────────┘        │
│                              ▼                                         │
│  ┌─────────────────────────────────────┐    ┌────────────────┐        │
│  │         CloudWatch                  │    │   DynamoDB     │        │
│  │  - Metrics Dashboards               │    │  - Portfolio   │        │
│  │  - Alarms                           │    │    State       │        │
│  │  - Logs                             │    │  - Metadata    │        │
│  └─────────────────────────────────────┘    └────────────────┘        │
└──────────────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        Training Pipeline                                 │
│                                                                          │
│  ┌──────────────┐      ┌──────────────┐      ┌──────────────┐         │
│  │   Feature    │─────▶│  RL Agent    │─────▶│  Evaluation  │         │
│  │ Engineering  │      │  (SAC/DDPG)  │      │ & Backtesting│         │
│  │              │      │   (JAX)      │      │              │         │
│  └──────────────┘      └──────────────┘      └──────────────┘         │
└─────────────────────────────────────────────────────────────────────────┘
```

## Component Interaction Flow

### 1. Data Pipeline

```
Market Data APIs
      │
      ▼
[Producer Script]
      │
      ▼
AWS Kinesis Stream
      │
      ├─────▶ Lambda: process_market_data
      │            │
      │            ▼
      │       S3: raw-data/
      │
      ├─────▶ Lambda: engineer_features
      │            │
      │            ▼
      │       S3: processed-data/
      │
      └─────▶ CloudWatch Metrics
```

### 2. Training Flow

```
Training Script
      │
      ├─────▶ Load Data from S3
      │            │
      │            ▼
      │       Create Environment
      │            │
      │            ▼
      ├─────▶ Initialize Agent (JAX)
      │            │
      │            ▼
      │       Training Loop
      │            │
      │            ├─ Collect Experiences
      │            ├─ Update Networks
      │            ├─ Log Metrics (CloudWatch)
      │            └─ Save Checkpoints (S3)
      │
      └─────▶ Evaluation & Backtesting
                   │
                   ▼
              Save Best Model
```

### 3. Deployment Flow

```
CI/CD Pipeline (GitHub Actions)
      │
      ├─ [Train Job]
      │       │
      │       ├─ Download Data
      │       ├─ Train Model
      │       ├─ Upload Artifacts
      │       └─ Send Metrics
      │
      ├─ [Validate Job]
      │       │
      │       ├─ Download Model
      │       ├─ Run Backtests
      │       ├─ Check Thresholds
      │       └─ Generate Reports
      │
      └─ [Deploy Job]
              │
              ├─ Upload to S3
              ├─ Update Lambda Config
              ├─ Update DynamoDB
              └─ Send Notifications
```

### 4. Inference Flow

```
Market Data Event
      │
      ▼
Lambda: run_inference
      │
      ├─────▶ Load Model from S3
      │
      ├─────▶ Load State from DynamoDB
      │
      ├─────▶ Run Forward Pass
      │
      ├─────▶ Generate Actions
      │
      ├─────▶ Store Results (DynamoDB)
      │
      └─────▶ Send Metrics (CloudWatch)
```

## RL Agent Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        SAC Agent                                 │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                    Actor Network                          │  │
│  │  State ──▶ [Dense 256] ──▶ [LayerNorm] ──▶ [ReLU]       │  │
│  │              │                                             │  │
│  │              ▼                                             │  │
│  │          [Dense 256] ──▶ [LayerNorm] ──▶ [ReLU]         │  │
│  │              │                                             │  │
│  │              ├─────▶ [Dense: action_dim] ──▶ Mean        │  │
│  │              │                                             │  │
│  │              └─────▶ [Dense: action_dim] ──▶ Log Std     │  │
│  │                                  │                         │  │
│  │                                  ▼                         │  │
│  │                            Reparameterization              │  │
│  │                                  │                         │  │
│  │                                  ▼                         │  │
│  │                            Action Output                   │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                   Critic Networks (Q1, Q2)                │  │
│  │  [State, Action] ──▶ [Concat]                            │  │
│  │                        │                                   │  │
│  │                        ▼                                   │  │
│  │                   [Dense 256] ──▶ [LayerNorm] ──▶ [ReLU] │  │
│  │                        │                                   │  │
│  │                        ▼                                   │  │
│  │                   [Dense 256] ──▶ [LayerNorm] ──▶ [ReLU] │  │
│  │                        │                                   │  │
│  │                        ▼                                   │  │
│  │                   [Dense 1] ──▶ Q-Value                   │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              Temperature Parameter (α)                     │  │
│  │  - Learned automatically                                   │  │
│  │  - Balances exploration vs exploitation                    │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## Trading Environment

```
┌─────────────────────────────────────────────────────────────────┐
│                    Trading Environment                           │
│                                                                  │
│  ┌────────────┐                                                 │
│  │   State    │                                                 │
│  │            │                                                 │
│  │  • Market features (OHLCV, indicators)                      │
│  │  • Portfolio weights                                         │
│  │  • Cash ratio                                               │
│  └────────────┘                                                 │
│        │                                                        │
│        ▼                                                        │
│  ┌────────────┐                                                 │
│  │   Action   │                                                 │
│  │            │                                                 │
│  │  • Target weights for each asset [-1, 1]                   │
│  │  • Continuous actions                                       │
│  └────────────┘                                                 │
│        │                                                        │
│        ▼                                                        │
│  ┌────────────────────────────────────────────┐               │
│  │         Portfolio Manager                   │               │
│  │                                             │               │
│  │  • Calculate position changes               │               │
│  │  • Apply transaction costs                  │               │
│  │  • Execute trades                           │               │
│  │  • Update positions                         │               │
│  └────────────────────────────────────────────┘               │
│        │                                                        │
│        ▼                                                        │
│  ┌────────────┐                                                 │
│  │   Reward   │                                                 │
│  │            │                                                 │
│  │  • Portfolio return                                         │
│  │  • Transaction costs penalty                                │
│  │  • Risk-adjusted metrics                                    │
│  └────────────┘                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## AWS Services Integration

```
┌─────────────────────────────────────────────────────────────────┐
│                      AWS Services Layer                          │
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐         │
│  │   Kinesis    │  │    Lambda    │  │      S3      │         │
│  │              │  │              │  │              │         │
│  │ • Streaming  │  │ • Processing │  │ • Storage    │         │
│  │ • Real-time  │  │ • Serverless │  │ • Versioning │         │
│  │ • Scalable   │  │ • Event-     │  │ • Lifecycle  │         │
│  │              │  │   driven     │  │              │         │
│  └──────────────┘  └──────────────┘  └──────────────┘         │
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐         │
│  │ CloudWatch   │  │  DynamoDB    │  │     IAM      │         │
│  │              │  │              │  │              │         │
│  │ • Monitoring │  │ • State      │  │ • Security   │         │
│  │ • Logging    │  │ • Metadata   │  │ • Roles      │         │
│  │ • Alarms     │  │ • NoSQL      │  │ • Policies   │         │
│  │              │  │              │  │              │         │
│  └──────────────┘  └──────────────┘  └──────────────┘         │
└─────────────────────────────────────────────────────────────────┘
```

## Data Flow

### Market Data → Model Training

```
1. Market APIs
      ↓
2. Kinesis Stream (real-time)
      ↓
3. Lambda (process_market_data)
      ↓
4. S3 (raw-data/)
      ↓
5. Lambda (engineer_features)
      ↓
6. S3 (processed-data/)
      ↓
7. Training Script
      ↓
8. JAX RL Agent
      ↓
9. S3 (models/)
      ↓
10. Deployment
```

## Security Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      Security Layers                             │
│                                                                  │
│  1. AWS IAM                                                      │
│     • Least privilege roles                                      │
│     • Service-specific policies                                  │
│     • No hardcoded credentials                                   │
│                                                                  │
│  2. Secrets Manager                                              │
│     • API keys encryption                                        │
│     • Automatic rotation                                         │
│     • Access logging                                             │
│                                                                  │
│  3. S3 Encryption                                                │
│     • AES-256 encryption                                         │
│     • Versioning enabled                                         │
│     • Access logs                                                │
│                                                                  │
│  4. VPC (Optional)                                               │
│     • Private subnets for Lambda                                 │
│     • Security groups                                            │
│     • Network isolation                                          │
└─────────────────────────────────────────────────────────────────┘
```

## Monitoring & Observability

```
┌─────────────────────────────────────────────────────────────────┐
│                   CloudWatch Dashboards                          │
│                                                                  │
│  ┌────────────────────────────────────────────┐                 │
│  │        Trading Performance                  │                 │
│  │  • Portfolio Value (time series)           │                 │
│  │  • Daily Returns (distribution)            │                 │
│  │  • Sharpe Ratio (gauge)                    │                 │
│  │  • Drawdown (time series)                  │                 │
│  │  • Number of Positions (count)             │                 │
│  └────────────────────────────────────────────┘                 │
│                                                                  │
│  ┌────────────────────────────────────────────┐                 │
│  │           System Health                     │                 │
│  │  • Lambda Duration (avg, p99)              │                 │
│  │  • Lambda Errors (count)                   │                 │
│  │  • Kinesis Records (throughput)            │                 │
│  │  • S3 Storage (size, requests)             │                 │
│  └────────────────────────────────────────────┘                 │
│                                                                  │
│  ┌────────────────────────────────────────────┐                 │
│  │           Model Metrics                     │                 │
│  │  • Actor Loss (time series)                │                 │
│  │  • Critic Loss (time series)               │                 │
│  │  • Q-values (distribution)                 │                 │
│  │  • Alpha (temperature)                     │                 │
│  └────────────────────────────────────────────┘                 │
└─────────────────────────────────────────────────────────────────┘
```

## Deployment Strategy

```
┌─────────────────────────────────────────────────────────────────┐
│                  Deployment Environments                         │
│                                                                  │
│  Development                                                     │
│      ↓                                                          │
│  ┌─────────┐                                                    │
│  │ Sandbox │ ← Safe testing environment                         │
│  └─────────┘   • Paper trading                                  │
│      ↓         • No real capital                                │
│      │         • Full monitoring                                │
│      │         • Manual validation                              │
│      ↓                                                          │
│  ┌─────────┐                                                    │
│  │ Staging │ ← Pre-production validation                        │
│  └─────────┘   • Replica of production                          │
│      ↓         • Load testing                                   │
│      │         • Integration tests                              │
│      │         • Stakeholder review                             │
│      ↓                                                          │
│  ┌──────────┐                                                   │
│  │Production│ ← Live trading (future)                           │
│  └──────────┘   • Real capital                                  │
│                 • Enhanced monitoring                            │
│                 • Gradual rollout                               │
│                 • Immediate rollback capability                 │
└─────────────────────────────────────────────────────────────────┘
```

## Technology Stack Summary

| Layer | Technologies |
|-------|-------------|
| **ML Framework** | JAX, Flax, Optax |
| **Cloud** | AWS (Kinesis, Lambda, S3, CloudWatch, DynamoDB) |
| **Data** | Pandas, NumPy, yfinance |
| **Features** | pandas-ta, ta-lib |
| **Environment** | Gymnasium |
| **CI/CD** | GitHub Actions |
| **Monitoring** | CloudWatch, Loguru |
| **Testing** | pytest |
| **Serialization** | Pickle, JSON, Parquet |

---

This architecture enables:
- ✅ Real-time data processing
- ✅ Scalable training pipeline
- ✅ Automated deployment
- ✅ Comprehensive monitoring
- ✅ Production-ready infrastructure
