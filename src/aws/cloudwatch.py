"""
CloudWatch monitoring and logging integration.
"""

import boto3
from typing import Dict, List, Optional
from datetime import datetime
from loguru import logger


class CloudWatchMonitor:
    """Monitor trading agent with CloudWatch."""

    def __init__(self, namespace: str = 'TradingAgent', region: str = 'us-east-1'):
        """
        Initialize CloudWatch monitor.

        Args:
            namespace: CloudWatch namespace
            region: AWS region
        """
        self.namespace = namespace
        self.region = region
        self.cloudwatch = boto3.client('cloudwatch', region_name=region)
        self.logs = boto3.client('logs', region_name=region)

    def put_metric(
        self,
        metric_name: str,
        value: float,
        unit: str = 'None',
        dimensions: Optional[List[Dict]] = None,
        timestamp: Optional[datetime] = None,
    ):
        """
        Put custom metric to CloudWatch.

        Args:
            metric_name: Metric name
            value: Metric value
            unit: Metric unit
            dimensions: Metric dimensions
            timestamp: Metric timestamp
        """
        try:
            metric_data = {
                'MetricName': metric_name,
                'Value': value,
                'Unit': unit,
            }

            if dimensions:
                metric_data['Dimensions'] = dimensions

            if timestamp:
                metric_data['Timestamp'] = timestamp
            else:
                metric_data['Timestamp'] = datetime.now()

            self.cloudwatch.put_metric_data(
                Namespace=self.namespace,
                MetricData=[metric_data]
            )

            logger.debug(f"Put metric: {metric_name} = {value}")

        except Exception as e:
            logger.error(f"Error putting metric: {e}")

    def put_trading_metrics(
        self,
        portfolio_value: float,
        daily_return: float,
        sharpe_ratio: float,
        drawdown: float,
        num_positions: int,
    ):
        """
        Put trading performance metrics.

        Args:
            portfolio_value: Current portfolio value
            daily_return: Daily return
            sharpe_ratio: Sharpe ratio
            drawdown: Current drawdown
            num_positions: Number of positions
        """
        metrics = [
            {'MetricName': 'PortfolioValue', 'Value': portfolio_value, 'Unit': 'None'},
            {'MetricName': 'DailyReturn', 'Value': daily_return, 'Unit': 'Percent'},
            {'MetricName': 'SharpeRatio', 'Value': sharpe_ratio, 'Unit': 'None'},
            {'MetricName': 'Drawdown', 'Value': drawdown, 'Unit': 'Percent'},
            {'MetricName': 'NumPositions', 'Value': num_positions, 'Unit': 'Count'},
        ]

        try:
            metric_data = []
            for metric in metrics:
                metric_data.append({
                    **metric,
                    'Timestamp': datetime.now(),
                })

            self.cloudwatch.put_metric_data(
                Namespace=self.namespace,
                MetricData=metric_data
            )

            logger.info("Put trading metrics to CloudWatch")

        except Exception as e:
            logger.error(f"Error putting trading metrics: {e}")

    def put_model_metrics(
        self,
        actor_loss: float,
        critic_loss: float,
        alpha: float,
        q_value: float,
    ):
        """
        Put model training metrics.

        Args:
            actor_loss: Actor loss
            critic_loss: Critic loss
            alpha: Temperature parameter
            q_value: Average Q-value
        """
        metrics = [
            {'MetricName': 'ActorLoss', 'Value': actor_loss, 'Unit': 'None'},
            {'MetricName': 'CriticLoss', 'Value': critic_loss, 'Unit': 'None'},
            {'MetricName': 'Alpha', 'Value': alpha, 'Unit': 'None'},
            {'MetricName': 'QValue', 'Value': q_value, 'Unit': 'None'},
        ]

        try:
            metric_data = []
            for metric in metrics:
                metric_data.append({
                    **metric,
                    'Timestamp': datetime.now(),
                })

            self.cloudwatch.put_metric_data(
                Namespace=self.namespace,
                MetricData=metric_data
            )

            logger.debug("Put model metrics to CloudWatch")

        except Exception as e:
            logger.error(f"Error putting model metrics: {e}")

    def create_alarm(
        self,
        alarm_name: str,
        metric_name: str,
        threshold: float,
        comparison_operator: str = 'GreaterThanThreshold',
        evaluation_periods: int = 1,
        period: int = 300,
        statistic: str = 'Average',
    ):
        """
        Create CloudWatch alarm.

        Args:
            alarm_name: Alarm name
            metric_name: Metric to alarm on
            threshold: Alarm threshold
            comparison_operator: Comparison operator
            evaluation_periods: Number of evaluation periods
            period: Period in seconds
            statistic: Statistic to evaluate
        """
        try:
            self.cloudwatch.put_metric_alarm(
                AlarmName=alarm_name,
                ComparisonOperator=comparison_operator,
                EvaluationPeriods=evaluation_periods,
                MetricName=metric_name,
                Namespace=self.namespace,
                Period=period,
                Statistic=statistic,
                Threshold=threshold,
                ActionsEnabled=False,  # Enable if you have SNS topic
                AlarmDescription=f'Alarm for {metric_name}',
            )

            logger.info(f"Created alarm: {alarm_name}")

        except Exception as e:
            logger.error(f"Error creating alarm: {e}")

    def create_log_group(self, log_group_name: str):
        """
        Create CloudWatch log group.

        Args:
            log_group_name: Log group name
        """
        try:
            self.logs.create_log_group(logGroupName=log_group_name)
            logger.info(f"Created log group: {log_group_name}")
        except self.logs.exceptions.ResourceAlreadyExistsException:
            logger.info(f"Log group already exists: {log_group_name}")
        except Exception as e:
            logger.error(f"Error creating log group: {e}")

    def put_log_events(
        self,
        log_group_name: str,
        log_stream_name: str,
        messages: List[str],
    ):
        """
        Put log events to CloudWatch Logs.

        Args:
            log_group_name: Log group name
            log_stream_name: Log stream name
            messages: List of log messages
        """
        try:
            # Create log stream if it doesn't exist
            try:
                self.logs.create_log_stream(
                    logGroupName=log_group_name,
                    logStreamName=log_stream_name
                )
            except self.logs.exceptions.ResourceAlreadyExistsException:
                pass

            # Prepare log events
            log_events = []
            for message in messages:
                log_events.append({
                    'timestamp': int(datetime.now().timestamp() * 1000),
                    'message': message,
                })

            # Put log events
            self.logs.put_log_events(
                logGroupName=log_group_name,
                logStreamName=log_stream_name,
                logEvents=log_events,
            )

            logger.debug(f"Put {len(messages)} log events")

        except Exception as e:
            logger.error(f"Error putting log events: {e}")

    def get_metric_statistics(
        self,
        metric_name: str,
        start_time: datetime,
        end_time: datetime,
        period: int = 300,
        statistics: List[str] = ['Average'],
    ) -> Optional[List[Dict]]:
        """
        Get metric statistics.

        Args:
            metric_name: Metric name
            start_time: Start time
            end_time: End time
            period: Period in seconds
            statistics: List of statistics to retrieve

        Returns:
            List of datapoints
        """
        try:
            response = self.cloudwatch.get_metric_statistics(
                Namespace=self.namespace,
                MetricName=metric_name,
                StartTime=start_time,
                EndTime=end_time,
                Period=period,
                Statistics=statistics,
            )

            return response.get('Datapoints', [])

        except Exception as e:
            logger.error(f"Error getting metric statistics: {e}")
            return None


class CloudWatchLogger:
    """Logger that sends logs to CloudWatch."""

    def __init__(
        self,
        log_group_name: str,
        log_stream_name: str,
        region: str = 'us-east-1',
    ):
        """
        Initialize CloudWatch logger.

        Args:
            log_group_name: Log group name
            log_stream_name: Log stream name
            region: AWS region
        """
        self.log_group_name = log_group_name
        self.log_stream_name = log_stream_name
        self.region = region

        self.logs = boto3.client('logs', region_name=region)
        self.buffer = []
        self.buffer_size = 10

        # Create log group and stream
        self._setup_logging()

    def _setup_logging(self):
        """Setup CloudWatch log group and stream."""
        try:
            self.logs.create_log_group(logGroupName=self.log_group_name)
        except self.logs.exceptions.ResourceAlreadyExistsException:
            pass

        try:
            self.logs.create_log_stream(
                logGroupName=self.log_group_name,
                logStreamName=self.log_stream_name
            )
        except self.logs.exceptions.ResourceAlreadyExistsException:
            pass

    def log(self, message: str, level: str = 'INFO'):
        """
        Log message.

        Args:
            message: Log message
            level: Log level
        """
        log_entry = f"[{level}] {message}"
        self.buffer.append(log_entry)

        if len(self.buffer) >= self.buffer_size:
            self.flush()

    def flush(self):
        """Flush buffered logs to CloudWatch."""
        if not self.buffer:
            return

        try:
            log_events = []
            for message in self.buffer:
                log_events.append({
                    'timestamp': int(datetime.now().timestamp() * 1000),
                    'message': message,
                })

            self.logs.put_log_events(
                logGroupName=self.log_group_name,
                logStreamName=self.log_stream_name,
                logEvents=log_events,
            )

            self.buffer = []

        except Exception as e:
            logger.error(f"Error flushing logs: {e}")


if __name__ == '__main__':
    # Example usage
    monitor = CloudWatchMonitor()

    # Put trading metrics
    monitor.put_trading_metrics(
        portfolio_value=105000.0,
        daily_return=0.5,
        sharpe_ratio=1.2,
        drawdown=0.05,
        num_positions=5,
    )

    # Create alarm
    monitor.create_alarm(
        alarm_name='HighDrawdown',
        metric_name='Drawdown',
        threshold=0.15,
        comparison_operator='GreaterThanThreshold',
    )
