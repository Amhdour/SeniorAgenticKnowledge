"""
Operations monitoring and metrics tracking.
Provides observability for ingestion, queries, and system health.
"""

import logging
import time
from typing import Dict, Any, List
from dataclasses import dataclass, field
from datetime import datetime
import json
import os

logger = logging.getLogger(__name__)


@dataclass
class Metrics:
    """System metrics."""
    ingestion_count: int = 0
    query_count: int = 0
    total_documents: int = 0
    avg_query_latency: float = 0.0
    avg_ingestion_latency: float = 0.0
    error_count: int = 0
    last_ingestion_time: str = ""
    last_query_time: str = ""
    query_latencies: List[float] = field(default_factory=list)
    ingestion_latencies: List[float] = field(default_factory=list)


class MetricsTracker:
    """Track and manage system metrics."""
    
    def __init__(self, metrics_file: str = "./data/metrics.json"):
        self.metrics_file = metrics_file
        self.metrics = Metrics()
        self._load_metrics()
    
    def _load_metrics(self) -> None:
        """Load metrics from file if exists."""
        if os.path.exists(self.metrics_file):
            try:
                with open(self.metrics_file, 'r') as f:
                    data = json.load(f)
                    self.metrics.ingestion_count = data.get('ingestion_count', 0)
                    self.metrics.query_count = data.get('query_count', 0)
                    self.metrics.total_documents = data.get('total_documents', 0)
                    self.metrics.error_count = data.get('error_count', 0)
                    self.metrics.last_ingestion_time = data.get('last_ingestion_time', '')
                    self.metrics.last_query_time = data.get('last_query_time', '')
            except Exception as e:
                logger.error(f"Error loading metrics: {e}")
    
    def _save_metrics(self) -> None:
        """Save metrics to file."""
        try:
            os.makedirs(os.path.dirname(self.metrics_file), exist_ok=True)
            with open(self.metrics_file, 'w') as f:
                json.dump({
                    'ingestion_count': self.metrics.ingestion_count,
                    'query_count': self.metrics.query_count,
                    'total_documents': self.metrics.total_documents,
                    'avg_query_latency': self.metrics.avg_query_latency,
                    'avg_ingestion_latency': self.metrics.avg_ingestion_latency,
                    'error_count': self.metrics.error_count,
                    'last_ingestion_time': self.metrics.last_ingestion_time,
                    'last_query_time': self.metrics.last_query_time,
                }, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving metrics: {e}")
    
    def record_ingestion(self, latency: float, doc_count: int) -> None:
        """Record ingestion metrics."""
        self.metrics.ingestion_count += 1
        self.metrics.total_documents += doc_count
        self.metrics.last_ingestion_time = datetime.utcnow().isoformat()
        
        self.metrics.ingestion_latencies.append(latency)
        if len(self.metrics.ingestion_latencies) > 100:
            self.metrics.ingestion_latencies.pop(0)
        
        self.metrics.avg_ingestion_latency = sum(self.metrics.ingestion_latencies) / len(self.metrics.ingestion_latencies)
        
        self._save_metrics()
        logger.info(f"Recorded ingestion: {doc_count} docs in {latency:.2f}s")
    
    def record_query(self, latency: float) -> None:
        """Record query metrics."""
        self.metrics.query_count += 1
        self.metrics.last_query_time = datetime.utcnow().isoformat()
        
        self.metrics.query_latencies.append(latency)
        if len(self.metrics.query_latencies) > 100:
            self.metrics.query_latencies.pop(0)
        
        self.metrics.avg_query_latency = sum(self.metrics.query_latencies) / len(self.metrics.query_latencies)
        
        self._save_metrics()
        logger.info(f"Recorded query: latency {latency:.2f}s")
    
    def record_error(self) -> None:
        """Record an error."""
        self.metrics.error_count += 1
        self._save_metrics()
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics."""
        return {
            'ingestion_count': self.metrics.ingestion_count,
            'query_count': self.metrics.query_count,
            'total_documents': self.metrics.total_documents,
            'avg_query_latency': round(self.metrics.avg_query_latency, 3),
            'avg_ingestion_latency': round(self.metrics.avg_ingestion_latency, 3),
            'error_count': self.metrics.error_count,
            'last_ingestion_time': self.metrics.last_ingestion_time,
            'last_query_time': self.metrics.last_query_time,
        }
    
    def get_health_check(self) -> Dict[str, Any]:
        """Get health check status."""
        return {
            'status': 'healthy',
            'timestamp': datetime.utcnow().isoformat(),
            'metrics': self.get_metrics()
        }


class PerformanceTimer:
    """Context manager for timing operations."""
    
    def __init__(self, name: str = "Operation"):
        self.name = name
        self.start_time = None
        self.end_time = None
        self.elapsed = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        self.elapsed = self.end_time - self.start_time
        logger.info(f"{self.name} completed in {self.elapsed:.2f}s")
