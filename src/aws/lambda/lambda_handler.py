"""
AWS Lambda functions for trading agent.
"""

import json
import boto3
import base64
from datetime import datetime
from typing import Dict, Any
import pandas as pd
import numpy as np


# Initialize AWS clients
s3_client = boto3.client('s3')
dynamodb = boto3.resource('dynamodb')
cloudwatch = boto3.client('cloudwatch')


def process_market_data(event: Dict, context: Any) -> Dict:
    """
    Lambda function to process market data from Kinesis.

    Args:
        event: Lambda event from Kinesis
        context: Lambda context

    Returns:
        Response dictionary
    """
    print(f"Processing {len(event['Records'])} records")

    processed_records = []
    errors = []

    for record in event['Records']:
        try:
            # Decode Kinesis data
            payload = base64.b64decode(record['kinesis']['data'])
            data = json.loads(payload)

            # Process the market data
            processed_data = {
                'symbol': data['symbol'],
                'timestamp': data['timestamp'],
                'price': data['close'],
                'volume': data['volume'],
                'processed_at': datetime.now().isoformat(),
            }

            # Store in S3
            bucket_name = 'trading-agent-data'
            key = f"processed-data/{data['symbol']}/{datetime.now().strftime('%Y/%m/%d')}/{record['kinesis']['sequenceNumber']}.json"

            s3_client.put_object(
                Bucket=bucket_name,
                Key=key,
                Body=json.dumps(processed_data),
                ContentType='application/json',
            )

            processed_records.append(processed_data)

            # Send metrics to CloudWatch
            cloudwatch.put_metric_data(
                Namespace='TradingAgent',
                MetricData=[
                    {
                        'MetricName': 'ProcessedRecords',
                        'Value': 1,
                        'Unit': 'Count',
                        'Timestamp': datetime.now(),
                    }
                ]
            )

        except Exception as e:
            print(f"Error processing record: {e}")
            errors.append(str(e))

    response = {
        'statusCode': 200,
        'body': json.dumps({
            'processed': len(processed_records),
            'errors': len(errors),
        })
    }

    return response


def engineer_features(event: Dict, context: Any) -> Dict:
    """
    Lambda function to engineer features from market data.

    Args:
        event: Lambda event
        context: Lambda context

    Returns:
        Response dictionary
    """
    try:
        # Get parameters from event
        symbol = event['symbol']
        start_date = event.get('start_date')
        end_date = event.get('end_date')

        print(f"Engineering features for {symbol}")

        # Load data from S3
        bucket_name = 'trading-agent-data'
        prefix = f"processed-data/{symbol}/"

        # List objects
        objects = s3_client.list_objects_v2(Bucket=bucket_name, Prefix=prefix)

        if 'Contents' not in objects:
            return {
                'statusCode': 404,
                'body': json.dumps({'error': 'No data found'})
            }

        # Load all data
        data_records = []
        for obj in objects['Contents'][:1000]:  # Limit to 1000 most recent
            response = s3_client.get_object(Bucket=bucket_name, Key=obj['Key'])
            data = json.loads(response['Body'].read())
            data_records.append(data)

        # Create DataFrame
        df = pd.DataFrame(data_records)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp')

        # Engineer features (simplified for Lambda)
        df['returns'] = df['price'].pct_change()
        df['sma_20'] = df['price'].rolling(20).mean()
        df['volatility'] = df['returns'].rolling(20).std()

        # Save features to S3
        features_key = f"features/{symbol}/features_{datetime.now().strftime('%Y%m%d')}.parquet"

        # Convert to parquet (more efficient)
        parquet_buffer = df.to_parquet()

        s3_client.put_object(
            Bucket=bucket_name,
            Key=features_key,
            Body=parquet_buffer,
        )

        return {
            'statusCode': 200,
            'body': json.dumps({
                'message': 'Features engineered successfully',
                's3_key': features_key,
                'num_records': len(df),
            })
        }

    except Exception as e:
        print(f"Error: {e}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }


def run_inference(event: Dict, context: Any) -> Dict:
    """
    Lambda function to run model inference.

    Args:
        event: Lambda event
        context: Lambda context

    Returns:
        Response dictionary
    """
    try:
        # Get model path and input data
        model_path = event.get('model_path', 'models/latest/model.pkl')
        state = event['state']

        print(f"Running inference with model: {model_path}")

        # Load model from S3
        bucket_name = 'trading-agent-data'

        try:
            response = s3_client.get_object(Bucket=bucket_name, Key=model_path)
            model_bytes = response['Body'].read()

            # In production, you would deserialize the JAX model here
            # For now, we'll use a placeholder
            action = [0.1, 0.2, 0.15, -0.1, 0.05, 0.1]  # Placeholder action

        except s3_client.exceptions.NoSuchKey:
            return {
                'statusCode': 404,
                'body': json.dumps({'error': 'Model not found'})
            }

        # Store action in DynamoDB
        table = dynamodb.Table('trading-agent-portfolio-state')
        table.put_item(
            Item={
                'timestamp': datetime.now().isoformat(),
                'action': action,
                'state': state,
            }
        )

        # Send metrics
        cloudwatch.put_metric_data(
            Namespace='TradingAgent',
            MetricData=[
                {
                    'MetricName': 'InferenceCount',
                    'Value': 1,
                    'Unit': 'Count',
                    'Timestamp': datetime.now(),
                }
            ]
        )

        return {
            'statusCode': 200,
            'body': json.dumps({
                'action': action,
                'timestamp': datetime.now().isoformat(),
            })
        }

    except Exception as e:
        print(f"Error: {e}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }


def scheduled_retrain(event: Dict, context: Any) -> Dict:
    """
    Lambda function triggered by EventBridge for scheduled retraining.

    Args:
        event: EventBridge event
        context: Lambda context

    Returns:
        Response dictionary
    """
    try:
        print("Starting scheduled model retraining")

        # Trigger training pipeline (e.g., via Step Functions or ECS task)
        # This is a simplified example

        # Get latest data from S3
        bucket_name = 'trading-agent-data'
        prefix = 'features/'

        # In production, you would:
        # 1. Load training data
        # 2. Trigger training job (SageMaker, ECS, etc.)
        # 3. Monitor training progress
        # 4. Validate new model
        # 5. Deploy if performance is better

        # For now, send notification
        cloudwatch.put_metric_data(
            Namespace='TradingAgent',
            MetricData=[
                {
                    'MetricName': 'RetrainingTriggered',
                    'Value': 1,
                    'Unit': 'Count',
                    'Timestamp': datetime.now(),
                }
            ]
        )

        return {
            'statusCode': 200,
            'body': json.dumps({
                'message': 'Retraining initiated',
                'timestamp': datetime.now().isoformat(),
            })
        }

    except Exception as e:
        print(f"Error: {e}")
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }
