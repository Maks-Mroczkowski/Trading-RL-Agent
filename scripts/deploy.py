#!/usr/bin/env python3
"""
Deployment script for RL trading agent.
"""

import sys
import argparse
import boto3
from pathlib import Path
from loguru import logger

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from aws.s3_manager import S3Manager


def deploy_model(
    model_path: str,
    environment: str,
    version: str = None,
):
    """
    Deploy model to specified environment.

    Args:
        model_path: Path to model file
        environment: Deployment environment
        version: Model version
    """
    logger.info(f"Deploying model to {environment} environment")

    # Initialize S3 manager
    s3_manager = S3Manager('trading-agent-data')

    # Upload model to S3
    s3_key = s3_manager.upload_model(
        model_path=model_path,
        model_name=f'{environment}-model',
        version=version,
    )

    logger.info(f"Model uploaded to S3: {s3_key}")

    # Update Lambda function environment variables
    lambda_client = boto3.client('lambda')

    try:
        response = lambda_client.update_function_configuration(
            FunctionName='model-inference',
            Environment={
                'Variables': {
                    'MODEL_PATH': s3_key,
                    'MODEL_VERSION': version or 'latest',
                    'ENVIRONMENT': environment,
                }
            }
        )
        logger.info("Updated Lambda function configuration")
    except Exception as e:
        logger.error(f"Error updating Lambda: {e}")

    # Update DynamoDB with deployment info
    dynamodb = boto3.resource('dynamodb')
    table = dynamodb.Table('trading-agent-model-metadata')

    try:
        from datetime import datetime
        table.put_item(
            Item={
                'model_id': f"{environment}-{version or 'latest'}",
                'deployment_time': datetime.now().isoformat(),
                's3_path': s3_key,
                'environment': environment,
                'status': 'deployed',
            }
        )
        logger.info("Updated deployment metadata in DynamoDB")
    except Exception as e:
        logger.error(f"Error updating DynamoDB: {e}")

    logger.info(f"Deployment to {environment} completed successfully")


def main():
    parser = argparse.ArgumentParser(description='Deploy RL trading agent')
    parser.add_argument(
        '--model-path',
        type=str,
        required=True,
        help='Path to model file'
    )
    parser.add_argument(
        '--environment',
        type=str,
        choices=['sandbox', 'staging', 'production'],
        required=True,
        help='Deployment environment'
    )
    parser.add_argument(
        '--version',
        type=str,
        help='Model version'
    )

    args = parser.parse_args()

    # Configure logging
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logger.add(
        f"logs/deployment_{args.environment}.log",
        rotation="10 MB",
    )

    # Validate model file exists
    if not Path(args.model_path).exists():
        logger.error(f"Model file not found: {args.model_path}")
        sys.exit(1)

    # Deploy
    try:
        deploy_model(
            model_path=args.model_path,
            environment=args.environment,
            version=args.version,
        )
    except Exception as e:
        logger.error(f"Deployment failed: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
