"""Domain plugin interfaces for extending ``MetricRegistry`` outside Core."""

from .protocols import MetricPlugin, apply_metric_plugins

__all__ = [
    "MetricPlugin",
    "apply_metric_plugins",
]
