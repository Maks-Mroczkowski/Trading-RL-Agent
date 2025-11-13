#!/usr/bin/env python3
"""
Setup AWS infrastructure for trading agent.
"""

import boto3
import yaml
from pathlib import Path
from loguru import logger


def setup_kinesis(config: dict):
    """Setup Kinesis stream."""
    kinesis = boto3.client('kinesis', region_name=config['region'])
    stream_name = config['kinesis']['stream_name']

    try:
        kinesis.create_stream(
            StreamName=stream_name,
            ShardCount=config['kinesis']['shard_count'],
        )
        logger.info(f"Created Kinesis stream: {stream_name}")
    except kinesis.exceptions.ResourceInUseException:
        logger.info(f"Kinesis stream already exists: {stream_name}")


def setup_s3(config: dict):
    """Setup S3 bucket."""
    s3 = boto3.client('s3', region_name=config['region'])
    bucket_name = config['s3']['bucket_name']

    try:
        if config['region'] == 'us-east-1':
            s3.create_bucket(Bucket=bucket_name)
        else:
            s3.create_bucket(
                Bucket=bucket_name,
                CreateBucketConfiguration={'LocationConstraint': config['region']}
            )
        logger.info(f"Created S3 bucket: {bucket_name}")

        # Enable versioning
        s3.put_bucket_versioning(
            Bucket=bucket_name,
            VersioningConfiguration={'Status': 'Enabled'}
        )
        logger.info("Enabled bucket versioning")

    except s3.exceptions.BucketAlreadyExists:
        logger.info(f"S3 bucket already exists: {bucket_name}")
    except s3.exceptions.BucketAlreadyOwnedByYou:
        logger.info(f"S3 bucket already owned: {bucket_name}")


def setup_dynamodb(config: dict):
    """Setup DynamoDB tables."""
    dynamodb = boto3.client('dynamodb', region_name=config['region'])

    for table_name, table_config in config['dynamodb']['tables'].items():
        try:
            dynamodb.create_table(
                TableName=table_config['name'],
                KeySchema=[
                    {'AttributeName': table_config['partition_key'], 'KeyType': 'HASH'},
                    {'AttributeName': table_config['sort_key'], 'KeyType': 'RANGE'},
                ],
                AttributeDefinitions=[
                    {'AttributeName': table_config['partition_key'], 'AttributeType': 'S'},
                    {'AttributeName': table_config['sort_key'], 'AttributeType': 'S'},
                ],
                BillingMode=table_config['billing_mode'],
            )
            logger.info(f"Created DynamoDB table: {table_config['name']}")
        except dynamodb.exceptions.ResourceInUseException:
            logger.info(f"DynamoDB table already exists: {table_config['name']}")


def setup_cloudwatch(config: dict):
    """Setup CloudWatch log groups."""
    logs = boto3.client('logs', region_name=config['region'])
    log_group = config['cloudwatch']['log_group']

    try:
        logs.create_log_group(logGroupName=log_group)
        logger.info(f"Created CloudWatch log group: {log_group}")

        logs.put_retention_policy(
            logGroupName=log_group,
            retentionInDays=config['cloudwatch']['retention_days']
        )
    except logs.exceptions.ResourceAlreadyExistsException:
        logger.info(f"CloudWatch log group already exists: {log_group}")


def setup_iam_roles(config: dict):
    """Setup IAM roles and policies."""
    iam = boto3.client('iam')

    # Lambda execution role
    trust_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "lambda.amazonaws.com"},
                "Action": "sts:AssumeRole"
            }
        ]
    }

    try:
        iam.create_role(
            RoleName=config['iam']['lambda_execution_role'],
            AssumeRolePolicyDocument=str(trust_policy),
            Description='Execution role for trading agent Lambda functions'
        )
        logger.info(f"Created IAM role: {config['iam']['lambda_execution_role']}")
    except iam.exceptions.EntityAlreadyExistsException:
        logger.info(f"IAM role already exists: {config['iam']['lambda_execution_role']}")


def main():
    """Setup all AWS infrastructure."""
    logger.info("Starting AWS infrastructure setup...")

    # Load config
    config_path = Path(__file__).parent.parent / 'config' / 'aws_config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Setup components
    logger.info("Setting up S3...")
    setup_s3(config)

    logger.info("Setting up Kinesis...")
    setup_kinesis(config)

    logger.info("Setting up DynamoDB...")
    setup_dynamodb(config)

    logger.info("Setting up CloudWatch...")
    setup_cloudwatch(config)

    logger.info("Setting up IAM roles...")
    setup_iam_roles(config)

    logger.info("AWS infrastructure setup completed!")


if __name__ == '__main__':
    main()
