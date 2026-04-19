"""
Periodic JSON persistence for in-memory metrics.

Writes to logs/metrics/metrics_YYYY-MM-DD.json (one JSON entry per line, ndjson).
Also provides format_status_message() used by /admin_status command.
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from monitoring.metrics_store import metrics

logger = logging.getLogger(__name__)

_METRICS_DIR = Path(__file__).resolve().parents[1] / "logs" / "metrics"


async def run_persistence_loop(interval_sec: int = 300) -> None:
    """
    Background coroutine. Launch with asyncio.create_task() at startup.
    Never raises - catches all exceptions internally to keep running.
    """
    _METRICS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Metrics persistence started (interval=%ds, dir=%s)", interval_sec, _METRICS_DIR)

    while True:
        await asyncio.sleep(interval_sec)
        try:
            _persist_snapshot()
        except Exception as exc:
            logger.error("Metrics persistence failed: %s", exc)


def _persist_snapshot() -> None:
    today = datetime.utcnow().strftime("%Y-%m-%d")
    filepath = _METRICS_DIR / f"metrics_{today}.json"

    entry = {
        "ts": datetime.utcnow().isoformat(),
        **metrics.snapshot(),
    }

    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    logger.debug("Metrics persisted to %s", filepath)


def format_status_message(health_results: Optional[List] = None) -> str:
    """
    Format a human-readable status message for the /admin_status command.

    Args:
        health_results: Optional list of HealthResult from health_checker.run_all_checks().

    Returns:
        Plain text status report.
    """
    snap = metrics.snapshot()

    llm = snap["llm"]
    sess = snap["sessions"]
    bot_m = snap["bot"]

    failure_rate = ""
    if llm["total_requests"] > 0:
        rate = llm["failures"] / llm["total_requests"] * 100
        failure_rate = f" ({rate:.1f}% fail)"

    lines = [
        "=== Bot Status ===",
        f"Uptime: {snap['uptime']}",
        "",
        "[ LLM ]",
        f"  Requests: {llm['total_requests']}{failure_rate}",
        f"  OK: {llm['successes']}  Failures: {llm['failures']}",
        f"  Connect errors: {llm['connect_errors']}  Timeouts: {llm['timeout_errors']}",
        f"  Avg response: {llm['avg_response_sec']}s  P95: {llm['p95_response_sec']}s",
    ]

    if llm["last_error_msg"]:
        if llm["last_error_at"]:
            ts = datetime.fromtimestamp(llm["last_error_at"]).strftime("%d.%m %H:%M:%S")
        else:
            ts = "?"
        lines.append(f"  Last error [{ts}]: {llm['last_error_msg']}")

    lines += [
        "",
        "[ Sessions ]",
        f"  Active now: {sess['currently_active']}",
        f"  Started: {sess['total_started']}  Completed: {sess['total_completed']}",
        f"  Total turns: {sess['total_turns']}",
        "",
        "[ Bot ]",
        f"  Messages: {bot_m['messages_processed']}  Commands: {bot_m['commands_processed']}",
        f"  Telegram errors: {bot_m['telegram_errors']}",
    ]

    if health_results:
        lines.append("")
        lines.append("[ Live Health Checks ]")
        for r in health_results:
            status = "OK  " if r.ok else "FAIL"
            lines.append(f"  [{status}] {r.component} ({r.latency_ms}ms): {r.detail}")

    return "\n".join(lines)
