"""
Monitoring package for MIPT Virtual Patient Bot.

Public API:
    metrics       - MetricsStore singleton (in-memory counters)
    alert_manager - AlertManager singleton (Telegram alerts to admin)
    ALERT_*       - Alert type constants
"""
from monitoring.metrics_store import metrics
from monitoring.alert_manager import (
    alert_manager,
    ALERT_OLLAMA_DOWN,
    ALERT_LLM_ERRORS,
    ALERT_DIALOG_FAILURES,
    ALERT_STARTUP_DEGRADED,
)

__all__ = [
    "metrics",
    "alert_manager",
    "ALERT_OLLAMA_DOWN",
    "ALERT_LLM_ERRORS",
    "ALERT_DIALOG_FAILURES",
    "ALERT_STARTUP_DEGRADED",
]
