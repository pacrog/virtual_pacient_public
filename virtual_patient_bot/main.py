"""
Точка входа для Telegram-бота виртуального пациента.

Объединяет основной router (bot.bot_runner) и RAG router
(bot.telegram_integration) в единый бот.
"""

import asyncio
import logging
import socket
import time
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Process lock: prevent two bot instances from running simultaneously.
# A socket bound to a loopback port acts as an exclusive lock — only one
# process can hold it, so a second start attempt exits cleanly.
# ---------------------------------------------------------------------------
_BOT_LOCK_PORT = 47654
_lock_socket = None  # type: ignore[var-annotated]


def _acquire_instance_lock() -> bool:
    global _lock_socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
    try:
        sock.bind(("127.0.0.1", _BOT_LOCK_PORT))
        _lock_socket = sock  # keep reference alive so GC doesn't release the port
        return True
    except OSError:
        sock.close()
        return False

# Корень пакета MIPT_virtual_pactient — для корректных импортов core/bot/...
_package_root = Path(__file__).resolve().parent.parent
if str(_package_root) not in sys.path:
    sys.path.insert(0, str(_package_root))

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.types import BotCommand, BotCommandScopeDefault

from core.config import settings
from bot.bot_runner import router as main_router
from bot.telegram_integration import (
    rag_router,
    initialize_rag_components,
    get_dialog_manager,
)
from monitoring import metrics, alert_manager, ALERT_STARTUP_DEGRADED
from monitoring.health_checker import run_all_checks
from monitoring.persistence import format_status_message, run_persistence_loop


async def main() -> None:
    token = settings.telegram_bot_token
    if token.startswith("123456"):
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN не задан. "
            "Укажите его в .env или в переменных окружения."
        )

    bot = Bot(
        token=token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )

    # --- Мониторинг: инициализация ---
    alert_manager.set_bot(bot, settings.admin_chat_id)
    metrics.bot.startup_time = time.time()

    dp = Dispatcher()

    # --- RAG система ---
    db_path = str(_package_root / "database" / "vidal_drugs.db")
    rag_ok = initialize_rag_components(db_path=db_path)

    if rag_ok:
        dp.include_router(rag_router)
        logging.info("RAG router подключен")
    else:
        logging.warning("RAG система не инициализирована — команды /rag_practice недоступны")

    # --- Основной router ---
    dp.include_router(main_router)

    # --- Команды бота ---
    commands = [
        BotCommand(command="start", description="Запустить практический сценарий"),
        BotCommand(command="demo", description="Показать демонстрационный сценарий"),
        BotCommand(command="complete", description="Завершить и получить оценку"),
        BotCommand(command="admin_status", description="Admin: статус системы"),
    ]
    if rag_ok:
        commands.extend([
            BotCommand(command="rag_practice", description="Практика с виртуальным пациентом (RAG)"),
            BotCommand(command="rag_test", description="Проверка статуса RAG системы"),
        ])
    await bot.set_my_commands(commands, scope=BotCommandScopeDefault())

    # --- Мониторинг: startup health check ---
    health = await run_all_checks(
        ollama_url=settings.ollama_base_url,
        bot_token=token,
        db_path=db_path,
        dialog_manager=get_dialog_manager(),
    )
    any_failed = any(not r.ok for r in health)
    header = "Bot started - DEGRADED" if any_failed else "Bot started - ALL OK"
    await alert_manager.send_startup_report(f"{header}\n\n{format_status_message(health)}")
    if any_failed:
        await alert_manager.send_alert(
            ALERT_STARTUP_DEGRADED,
            "Один или несколько компонентов не прошли проверку при старте."
        )

    # --- Мониторинг: периодическое сохранение метрик ---
    asyncio.create_task(run_persistence_loop(settings.metrics_persist_interval_sec))

    logging.info("Бот запущен и готов к работе")
    await dp.start_polling(bot)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    if not _acquire_instance_lock():
        logging.error(
            "Другой экземпляр бота уже запущен (порт %d занят). Завершение.",
            _BOT_LOCK_PORT,
        )
        sys.exit(1)
    asyncio.run(main())
