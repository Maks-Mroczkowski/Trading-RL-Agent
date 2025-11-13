"""
Market data streaming processor using AWS Kinesis.
"""

import json
import time
import boto3
from typing import Dict, List, Optional
import pandas as pd
from datetime import datetime
import yfinance as yf
from loguru import logger


class MarketDataStreamer:
    """Stream market data to AWS Kinesis."""

    def __init__(
        self,
        stream_name: str,
        region: str = 'us-east-1',
        partition_key: str = 'symbol',
    ):
        """
        Initialize market data streamer.

        Args:
            stream_name: Kinesis stream name
            region: AWS region
            partition_key: Partition key for Kinesis
        """
        self.stream_name = stream_name
        self.region = region
        self.partition_key = partition_key

        # Initialize Kinesis client
        self.kinesis_client = boto3.client('kinesis', region_name=region)

    def put_record(self, data: Dict, partition_key: str) -> Dict:
        """
        Put single record to Kinesis stream.

        Args:
            data: Data to send
            partition_key: Partition key

        Returns:
            Response from Kinesis
        """
        try:
            response = self.kinesis_client.put_record(
                StreamName=self.stream_name,
                Data=json.dumps(data),
                PartitionKey=partition_key,
            )
            return response
        except Exception as e:
            logger.error(f"Error putting record to Kinesis: {e}")
            raise

    def put_records(self, records: List[Dict]) -> Dict:
        """
        Put multiple records to Kinesis stream.

        Args:
            records: List of records to send

        Returns:
            Response from Kinesis
        """
        try:
            kinesis_records = []
            for record in records:
                kinesis_records.append({
                    'Data': json.dumps(record['data']),
                    'PartitionKey': record.get('partition_key', self.partition_key),
                })

            response = self.kinesis_client.put_records(
                StreamName=self.stream_name,
                Records=kinesis_records,
            )
            return response
        except Exception as e:
            logger.error(f"Error putting records to Kinesis: {e}")
            raise

    def stream_market_data(
        self,
        symbols: List[str],
        interval: int = 60,
        duration: Optional[int] = None,
    ):
        """
        Stream market data continuously.

        Args:
            symbols: List of symbols to stream
            interval: Update interval in seconds
            duration: Duration to stream in seconds (None for infinite)
        """
        start_time = time.time()
        iteration = 0

        logger.info(f"Starting market data stream for {symbols}")

        while True:
            try:
                # Check if duration exceeded
                if duration and (time.time() - start_time) > duration:
                    logger.info("Stream duration exceeded, stopping")
                    break

                # Fetch latest market data
                records = []
                for symbol in symbols:
                    try:
                        data = self._fetch_market_data(symbol)
                        if data:
                            records.append({
                                'data': data,
                                'partition_key': symbol,
                            })
                    except Exception as e:
                        logger.error(f"Error fetching data for {symbol}: {e}")

                # Send to Kinesis
                if records:
                    response = self.put_records(records)
                    failed_count = response.get('FailedRecordCount', 0)

                    if failed_count > 0:
                        logger.warning(f"Failed to send {failed_count} records")
                    else:
                        logger.info(f"Sent {len(records)} records to Kinesis")

                iteration += 1

                # Wait for next interval
                time.sleep(interval)

            except KeyboardInterrupt:
                logger.info("Stream interrupted by user")
                break
            except Exception as e:
                logger.error(f"Error in streaming loop: {e}")
                time.sleep(interval)

        logger.info(f"Stream stopped after {iteration} iterations")

    def _fetch_market_data(self, symbol: str) -> Optional[Dict]:
        """
        Fetch latest market data for symbol.

        Args:
            symbol: Stock symbol

        Returns:
            Market data dictionary
        """
        try:
            ticker = yf.Ticker(symbol)

            # Get latest data
            hist = ticker.history(period='1d', interval='1m')

            if hist.empty:
                return None

            # Get latest bar
            latest = hist.iloc[-1]

            data = {
                'symbol': symbol,
                'timestamp': datetime.now().isoformat(),
                'open': float(latest['Open']),
                'high': float(latest['High']),
                'low': float(latest['Low']),
                'close': float(latest['Close']),
                'volume': int(latest['Volume']),
            }

            # Get additional info
            info = ticker.info
            if info:
                data['market_cap'] = info.get('marketCap')
                data['pe_ratio'] = info.get('trailingPE')

            return data

        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {e}")
            return None


class KinesisConsumer:
    """Consume data from Kinesis stream."""

    def __init__(
        self,
        stream_name: str,
        region: str = 'us-east-1',
        shard_id: str = 'shardId-000000000000',
    ):
        """
        Initialize Kinesis consumer.

        Args:
            stream_name: Kinesis stream name
            region: AWS region
            shard_id: Shard ID to consume from
        """
        self.stream_name = stream_name
        self.region = region
        self.shard_id = shard_id

        # Initialize Kinesis client
        self.kinesis_client = boto3.client('kinesis', region_name=region)

    def consume(self, callback, max_records: int = 100, sleep_interval: int = 1):
        """
        Consume records from stream.

        Args:
            callback: Function to process each record
            max_records: Maximum records to fetch per iteration
            sleep_interval: Sleep interval between fetches
        """
        # Get shard iterator
        response = self.kinesis_client.get_shard_iterator(
            StreamName=self.stream_name,
            ShardId=self.shard_id,
            ShardIteratorType='LATEST',
        )

        shard_iterator = response['ShardIterator']

        logger.info(f"Starting to consume from {self.stream_name}")

        while True:
            try:
                # Get records
                response = self.kinesis_client.get_records(
                    ShardIterator=shard_iterator,
                    Limit=max_records,
                )

                records = response['Records']
                shard_iterator = response['NextShardIterator']

                # Process records
                for record in records:
                    data = json.loads(record['Data'])
                    callback(data)

                if records:
                    logger.info(f"Processed {len(records)} records")

                # Sleep before next fetch
                time.sleep(sleep_interval)

            except KeyboardInterrupt:
                logger.info("Consumer interrupted by user")
                break
            except Exception as e:
                logger.error(f"Error consuming records: {e}")
                time.sleep(sleep_interval)


def process_record(record: Dict):
    """
    Example callback to process Kinesis record.

    Args:
        record: Record data
    """
    logger.info(f"Processing record: {record['symbol']} @ {record['close']}")
    # Add your processing logic here


if __name__ == '__main__':
    # Example usage
    import argparse

    parser = argparse.ArgumentParser(description='Stream market data to Kinesis')
    parser.add_argument('--stream-name', type=str, default='market-data-stream')
    parser.add_argument('--symbols', type=str, nargs='+', default=['AAPL', 'MSFT', 'GOOGL'])
    parser.add_argument('--interval', type=int, default=60)
    parser.add_argument('--mode', type=str, choices=['producer', 'consumer'], default='producer')

    args = parser.parse_args()

    if args.mode == 'producer':
        streamer = MarketDataStreamer(stream_name=args.stream_name)
        streamer.stream_market_data(
            symbols=args.symbols,
            interval=args.interval,
        )
    else:
        consumer = KinesisConsumer(stream_name=args.stream_name)
        consumer.consume(callback=process_record)
