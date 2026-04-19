"""
Alert manager: sends Telegram messages to admin chat.
Rate-limited per alert_type to avoid flooding.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Alert type constants
ALERT_OLLAMA_DOWN = "ollama_down"
ALERT_LLM_ERRORS = "llm_errors"
ALERT_DIALOG_FAILURES = "dialog_failures"
ALERT_STARTUP_DEGRADED = "startup_degraded"


class AlertManager:
    """
    Sends rate-limited alerts to admin chat using the aiogram Bot instance.

    Usage:
        alert_manager = AlertManager(cooldown_sec=300)
        alert_manager.set_bot(bot_instance, admin_chat_id)
        await alert_manager.send_alert(ALERT_OLLAMA_DOWN, "Ollama unreachable")
    """

    def __init__(self, cooldown_sec: int = 300) -> None:
        self._cooldown_sec = cooldown_sec
        self._last_sent: Dict[str, float] = {}
        self._bot: Optional[Any] = None
        self._admin_chat_id: str = ""

    def set_bot(self, bot: Any, admin_chat_id: str) -> None:
        """Inject the aiogram Bot instance after it is created."""
        self._bot = bot
        self._admin_chat_id = str(admin_chat_id).strip()

    def is_configured(self) -> bool:
        return self._bot is not None and bool(self._admin_chat_id)

    def _is_cooldown_active(self, alert_type: str) -> bool:
        last = self._last_sent.get(alert_type, 0.0)
        return (time.time() - last) < self._cooldown_sec

    async def send_alert(self, alert_type: str, message: str) -> bool:
        """
        Send an alert to admin if cooldown has expired.

        Returns True if the message was actually sent.
        """
        if not self.is_configured():
            logger.warning("AlertManager not configured (no bot or admin_chat_id)")
            return False

        if self._is_cooldown_active(alert_type):
            logger.debug("Alert '%s' suppressed (cooldown active)", alert_type)
            return False

        try:
            text = f"[ALERT] {alert_type}\n{message}"
            await self._bot.send_message(chat_id=self._admin_chat_id, text=text)
            self._last_sent[alert_type] = time.time()
            logger.info("Alert sent to admin: %s", alert_type)
            return True
        except Exception as exc:
            logger.error("Failed to send alert '%s': %s", alert_type, exc)
            return False

    async def send_startup_report(self, report_text: str) -> None:
        """Send startup health report unconditionally (bypasses cooldown)."""
        if not self.is_configured():
            logger.info("Admin chat not configured, skipping startup report")
            return
        try:
            await self._bot.send_message(
                chat_id=self._admin_chat_id,
                text=report_text,
            )
            logger.info("Startup report sent to admin")
        except Exception as exc:
            logger.error("Failed to send startup report: %s", exc)


# Module-level singleton
alert_manager = AlertManager()
