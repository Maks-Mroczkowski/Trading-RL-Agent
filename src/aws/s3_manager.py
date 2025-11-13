"""
S3 manager for model artifacts and data storage.
"""

import boto3
import os
from typing import Optional, List
import pickle
import json
from loguru import logger
from datetime import datetime


class S3Manager:
    """Manage S3 operations for trading agent."""

    def __init__(self, bucket_name: str, region: str = 'us-east-1'):
        """
        Initialize S3 manager.

        Args:
            bucket_name: S3 bucket name
            region: AWS region
        """
        self.bucket_name = bucket_name
        self.region = region
        self.s3_client = boto3.client('s3', region_name=region)
        self.s3_resource = boto3.resource('s3', region_name=region)

    def upload_file(self, local_path: str, s3_key: str) -> bool:
        """
        Upload file to S3.

        Args:
            local_path: Local file path
            s3_key: S3 object key

        Returns:
            Success status
        """
        try:
            self.s3_client.upload_file(local_path, self.bucket_name, s3_key)
            logger.info(f"Uploaded {local_path} to s3://{self.bucket_name}/{s3_key}")
            return True
        except Exception as e:
            logger.error(f"Error uploading file: {e}")
            return False

    def download_file(self, s3_key: str, local_path: str) -> bool:
        """
        Download file from S3.

        Args:
            s3_key: S3 object key
            local_path: Local file path

        Returns:
            Success status
        """
        try:
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            self.s3_client.download_file(self.bucket_name, s3_key, local_path)
            logger.info(f"Downloaded s3://{self.bucket_name}/{s3_key} to {local_path}")
            return True
        except Exception as e:
            logger.error(f"Error downloading file: {e}")
            return False

    def upload_model(self, model_path: str, model_name: str, version: str = None) -> str:
        """
        Upload model to S3.

        Args:
            model_path: Local model file path
            model_name: Model name
            version: Model version (if None, uses timestamp)

        Returns:
            S3 key of uploaded model
        """
        if version is None:
            version = datetime.now().strftime('%Y%m%d_%H%M%S')

        s3_key = f"models/{model_name}/v{version}/model.pkl"

        success = self.upload_file(model_path, s3_key)

        if success:
            # Also upload as 'latest'
            latest_key = f"models/{model_name}/latest/model.pkl"
            self.s3_client.copy_object(
                Bucket=self.bucket_name,
                CopySource={'Bucket': self.bucket_name, 'Key': s3_key},
                Key=latest_key,
            )
            logger.info(f"Updated latest model: {latest_key}")

        return s3_key

    def download_model(self, model_name: str, version: str = 'latest', local_path: str = None) -> Optional[str]:
        """
        Download model from S3.

        Args:
            model_name: Model name
            version: Model version or 'latest'
            local_path: Local path to save model

        Returns:
            Local path of downloaded model
        """
        s3_key = f"models/{model_name}/{version}/model.pkl"

        if local_path is None:
            local_path = f"./models/{model_name}_{version}.pkl"

        success = self.download_file(s3_key, local_path)

        return local_path if success else None

    def upload_data(self, data, s3_key: str, format: str = 'json') -> bool:
        """
        Upload data to S3.

        Args:
            data: Data to upload
            s3_key: S3 object key
            format: Data format ('json', 'pickle', 'csv')

        Returns:
            Success status
        """
        try:
            if format == 'json':
                body = json.dumps(data)
                content_type = 'application/json'
            elif format == 'pickle':
                body = pickle.dumps(data)
                content_type = 'application/octet-stream'
            elif format == 'csv':
                if hasattr(data, 'to_csv'):
                    body = data.to_csv()
                    content_type = 'text/csv'
                else:
                    raise ValueError("Data must be pandas DataFrame for CSV format")
            else:
                raise ValueError(f"Unsupported format: {format}")

            self.s3_client.put_object(
                Bucket=self.bucket_name,
                Key=s3_key,
                Body=body,
                ContentType=content_type,
            )

            logger.info(f"Uploaded data to s3://{self.bucket_name}/{s3_key}")
            return True

        except Exception as e:
            logger.error(f"Error uploading data: {e}")
            return False

    def list_objects(self, prefix: str, max_keys: int = 1000) -> List[str]:
        """
        List objects with given prefix.

        Args:
            prefix: S3 key prefix
            max_keys: Maximum number of keys to return

        Returns:
            List of S3 keys
        """
        try:
            response = self.s3_client.list_objects_v2(
                Bucket=self.bucket_name,
                Prefix=prefix,
                MaxKeys=max_keys,
            )

            if 'Contents' not in response:
                return []

            keys = [obj['Key'] for obj in response['Contents']]
            return keys

        except Exception as e:
            logger.error(f"Error listing objects: {e}")
            return []

    def delete_object(self, s3_key: str) -> bool:
        """
        Delete object from S3.

        Args:
            s3_key: S3 object key

        Returns:
            Success status
        """
        try:
            self.s3_client.delete_object(Bucket=self.bucket_name, Key=s3_key)
            logger.info(f"Deleted s3://{self.bucket_name}/{s3_key}")
            return True
        except Exception as e:
            logger.error(f"Error deleting object: {e}")
            return False

    def get_object_metadata(self, s3_key: str) -> Optional[dict]:
        """
        Get object metadata.

        Args:
            s3_key: S3 object key

        Returns:
            Metadata dictionary
        """
        try:
            response = self.s3_client.head_object(Bucket=self.bucket_name, Key=s3_key)
            return {
                'size': response['ContentLength'],
                'last_modified': response['LastModified'],
                'content_type': response.get('ContentType'),
            }
        except Exception as e:
            logger.error(f"Error getting metadata: {e}")
            return None

    def create_bucket_if_not_exists(self):
        """Create S3 bucket if it doesn't exist."""
        try:
            self.s3_client.head_bucket(Bucket=self.bucket_name)
            logger.info(f"Bucket {self.bucket_name} already exists")
        except:
            try:
                if self.region == 'us-east-1':
                    self.s3_client.create_bucket(Bucket=self.bucket_name)
                else:
                    self.s3_client.create_bucket(
                        Bucket=self.bucket_name,
                        CreateBucketConfiguration={'LocationConstraint': self.region}
                    )
                logger.info(f"Created bucket {self.bucket_name}")

                # Enable versioning
                versioning = self.s3_resource.BucketVersioning(self.bucket_name)
                versioning.enable()
                logger.info("Enabled versioning")

            except Exception as e:
                logger.error(f"Error creating bucket: {e}")


if __name__ == '__main__':
    # Example usage
    s3_manager = S3Manager('trading-agent-data')
    s3_manager.create_bucket_if_not_exists()

    # List models
    models = s3_manager.list_objects('models/')
    print(f"Found {len(models)} models")
