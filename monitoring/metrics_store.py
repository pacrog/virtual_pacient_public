"""
In-memory metrics registry.

Thread/async-safe via Python's GIL for simple integer increments.
Provides snapshot() -> dict for both the admin command and the JSON persister.
No external dependencies.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional


@dataclass
class LLMMetrics:
    total_requests: int = 0
    total_successes: int = 0
    total_failures: int = 0
    connect_errors: int = 0
    timeout_errors: int = 0
    # Rolling window for recent response times (last 100 entries)
    response_times_sec: Deque[float] = field(default_factory=lambda: deque(maxlen=100))
    last_error_at: Optional[float] = None
    last_error_msg: str = ""

    def avg_response_time(self) -> float:
        if not self.response_times_sec:
            return 0.0
        return sum(self.response_times_sec) / len(self.response_times_sec)

    def p95_response_time(self) -> float:
        if not self.response_times_sec:
            return 0.0
        sorted_times = sorted(self.response_times_sec)
        idx = max(0, int(len(sorted_times) * 0.95) - 1)
        return sorted_times[idx]


@dataclass
class SessionMetrics:
    total_started: int = 0
    total_completed: int = 0
    currently_active: int = 0
    total_turns: int = 0


@dataclass
class BotMetrics:
    startup_time: Optional[float] = None
    telegram_errors: int = 0
    messages_processed: int = 0
    commands_processed: int = 0


class MetricsStore:
    """
    Singleton registry. Import the module-level `metrics` instance everywhere.
    """

    def __init__(self) -> None:
        self.llm = LLMMetrics()
        self.sessions = SessionMetrics()
        self.bot = BotMetrics()
        self._started_at: float = time.time()

    # ------------------------------------------------------------------
    # LLM recording
    # ------------------------------------------------------------------

    def record_llm_call(
        self,
        duration_sec: float,
        success: bool,
        error_type: str = "",
    ) -> None:
        self.llm.total_requests += 1
        if success:
            self.llm.total_successes += 1
            self.llm.response_times_sec.append(duration_sec)
        else:
            self.llm.total_failures += 1
            self.llm.last_error_at = time.time()
            self.llm.last_error_msg = error_type
            error_lower = error_type.lower()
            if "connect" in error_lower:
                self.llm.connect_errors += 1
            elif "timeout" in error_lower:
                self.llm.timeout_errors += 1

    # ------------------------------------------------------------------
    # Session recording
    # ------------------------------------------------------------------

    def record_session_start(self) -> None:
        self.sessions.total_started += 1
        self.sessions.currently_active += 1

    def record_session_end(self) -> None:
        self.sessions.total_completed += 1
        self.sessions.currently_active = max(0, self.sessions.currently_active - 1)

    def record_turn(self) -> None:
        self.sessions.total_turns += 1

    # ------------------------------------------------------------------
    # Snapshot for display / persistence
    # ------------------------------------------------------------------

    def snapshot(self) -> Dict:
        uptime_sec = int(time.time() - self._started_at)
        h, rem = divmod(uptime_sec, 3600)
        m, s = divmod(rem, 60)

        llm = self.llm
        sess = self.sessions
        bot = self.bot

        return {
            "uptime": f"{h}h {m}m {s}s",
            "llm": {
                "total_requests": llm.total_requests,
                "successes": llm.total_successes,
                "failures": llm.total_failures,
                "connect_errors": llm.connect_errors,
                "timeout_errors": llm.timeout_errors,
                "avg_response_sec": round(llm.avg_response_time(), 2),
                "p95_response_sec": round(llm.p95_response_time(), 2),
                "last_error_at": llm.last_error_at,
                "last_error_msg": llm.last_error_msg,
            },
            "sessions": {
                "total_started": sess.total_started,
                "total_completed": sess.total_completed,
                "currently_active": sess.currently_active,
                "total_turns": sess.total_turns,
            },
            "bot": {
                "messages_processed": bot.messages_processed,
                "commands_processed": bot.commands_processed,
                "telegram_errors": bot.telegram_errors,
            },
        }


# Module-level singleton - import this everywhere
metrics = MetricsStore()
