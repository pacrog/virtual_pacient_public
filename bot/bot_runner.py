from __future__ import annotations

import asyncio
import logging
import tempfile
import time
from pathlib import Path
from typing import Optional

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.types import BotCommand, Message

from core.config import settings, get_settings
from core.speech_recognition import build_speech_recognizer, SpeechRecognizer
from models.schemas import (
    DrugSelectionInput,
    PatientProfile,
    PatientState,
)
from services.lesson_service import (
    complete_lesson,
    initialize_lesson,
    process_turn,
)
from services.state_machine import state_machine
from monitoring import metrics, alert_manager, ALERT_STARTUP_DEGRADED
from monitoring.health_checker import run_all_checks
from monitoring.persistence import format_status_message, run_persistence_loop

logger = logging.getLogger(__name__)

_speech_recognizer: Optional[SpeechRecognizer] = None


def _get_speech_recognizer() -> Optional[SpeechRecognizer]:
    global _speech_recognizer
    if _speech_recognizer is None:
        recognizer, err = build_speech_recognizer(get_settings())
        if err:
            logger.warning("STT недоступен: %s", err)
        _speech_recognizer = recognizer
    return _speech_recognizer


router = Router()

DEMO_START = (
    "Привет! Я виртуальный пациент. Со мной можно потренировать навыки продажи и выбора терапии.\n"
    "Выберите тему для изучения"
)
DEMO_SCENARIO = (
    "Тема: ОРВИ → уровень «Практика».\n"
    "Условия задания:\n"
    "Целевой препарат: Арпефлю (остаток 87 дн., план продаж 32 шт.)\n"
    "Комплиментарные товары: Ремантадин, Парацетамол\n"
    "Задачи:\n"
    "1. Выявить потребность клиента (ребёнок восьми лет)\n"
    "2. Предложить Арпефлю или эквивалент\n"
    "3. Согласовать продажу и закрыть разговор\n"
    "4. Предложить дополнительный товар (витамины, сопутствующая терапия)\n"
    "Скрытый запрос клиента: Обоснуйте выбор и приоритизируйте нужный бренд."
)
DEMO_DIALOGUE = (
    "Распознанный текст (демо):\n"
    "- Здравствуйте, дайте мне что-нибудь противовирусное.\n"
    "- Здравствуйте, давно болеете?\n"
    "- Уже 3 день\n"
    "- Тогда рекомендую вам взять кагоцел, его можно применять при запоздалом начале лечения\n"
    "- Хорошо, давайте\n"
    "- Еще какие-то симптомы беспокоят?\n"
    "- Да, насморк, температура и головная боль уже замучали\n"
    "- Тогда дополнительно вам рекомендую Колдакт Флю Плюс 1 таб 2 раза в день и все симптомы уйдут\n"
    "- Спасибо, давайте все"
)
DEMO_EVAL = (
    "Оценка практики:\n"
    "- Верность рекомендации: (вес 39%)\n"
    "- Приоритет продаж: (вес 38%)\n"
    "- Доп. продажа: (вес 22%)\n"
    "Итоговый балл: 0 / 100\n\n"
    "Нет упоминания целевого препарата (Арпефлю).\n"
    "Стоит выделить препарат с коротким сроком — Арпефлю.\n"
    "Добавьте сопутствующий товар: Ремантадин, Парацетамол."
)


def _build_patient() -> PatientState:
    profile = PatientProfile(
        age=32,
        gender="female",
        pregnancy_status="II trimester",
        chronic_conditions=["анемия"],
        liver_impaired=False,
        kidney_impaired=False,
    )
    return PatientState(
        profile=profile,
        symptoms=["лихорадка", "насморк", "боль в горле"],
        budget_rub=600,
        preference_forms=["таблетки", "суспензия"],
        emotional_state="усталая, торопится",
        trust_score=0.5,
    )


@router.message(CommandStart())
async def handle_start(message: Message) -> None:
    metrics.bot.commands_processed += 1
    patient = _build_patient()
    payload = DrugSelectionInput(
        patient=patient,
        topic_id="orvi",
        strategy_id="symptomatic_therapy",
        category="Симптоматическая терапия",
    )
    try:
        session = await initialize_lesson(payload)
    except ValueError as exc:
        await message.answer(f"Не удалось подобрать препарат: {exc}")
        return
    await state_machine.bind_user(str(message.from_user.id), session.session_id)
    await message.answer(
        "Новый сценарий практики запущен. Клиент обращается:\n"
        f"{session.transcript[-1]['text']}\n\n"
        "Ответьте клиенту, чтобы продолжить диалог.\n\n"
        "Для просмотра демонстрационного сценария используйте команду /demo.",
        parse_mode=ParseMode.HTML,
    )


@router.message(Command("demo"))
async def handle_demo(message: Message) -> None:
    metrics.bot.commands_processed += 1
    for block in (DEMO_START, DEMO_SCENARIO, DEMO_DIALOGUE, DEMO_EVAL):
        await message.answer(block)


async def _get_session_id(message: Message) -> Optional[str]:
    return await state_machine.get_session_for_user(str(message.from_user.id))


@router.message(Command("complete"))
async def handle_complete(message: Message) -> None:
    metrics.bot.commands_processed += 1
    session_id = await _get_session_id(message)
    if not session_id:
        await message.answer("Сессия не найдена. Используйте /start.")
        return
    result = await complete_lesson(session_id)
    await message.answer(
        "Оценка урока:\n"
        f"Clinical: {result.clinical_score}\n"
        f"Pharmacy: {result.pharmacy_score}\n"
        f"Communication: {result.communication_score}\n"
        f"Upsell: {result.upsell_score}\n"
        f"Комментарий: {result.feedback.get('summary','-')}"
    )


@router.message(Command("admin_status"))
async def handle_admin_status(message: Message) -> None:
    """
    Live system status for admin. Silently ignored for non-admin users.
    """
    admin_id = settings.admin_chat_id
    if admin_id and str(message.from_user.id) != admin_id:
        return

    metrics.bot.commands_processed += 1
    await message.answer("Running health checks...")

    from bot.telegram_integration import get_dialog_manager
    dialog_manager = get_dialog_manager()

    health = await run_all_checks(
        ollama_url=settings.ollama_base_url,
        bot_token=settings.telegram_bot_token,
        dialog_manager=dialog_manager,
    )

    text = format_status_message(health)
    await message.answer(text)


@router.message(F.voice)
async def handle_voice(message: Message) -> None:
    metrics.bot.messages_processed += 1
    recognizer = _get_speech_recognizer()
    if recognizer is None:
        await message.reply("Голосовые сообщения недоступны — распознавание речи не настроено.")
        return

    voice = message.voice
    file = await message.bot.get_file(voice.file_id)

    with tempfile.TemporaryDirectory() as tmp_dir:
        ogg_path = Path(tmp_dir) / f"{voice.file_id}.ogg"
        await message.bot.download_file(file.file_path, ogg_path)
        transcript = await recognizer.transcribe(ogg_path)

    if not transcript:
        await message.reply("Не удалось распознать речь, попробуйте ещё раз.")
        return

    await message.reply(f"Распознано: {transcript}")

    session_id = await _get_session_id(message)
    if not session_id:
        return
    state = await process_turn(session_id, transcript)
    await message.answer(state.transcript[-1]["text"])


@router.message()
async def handle_dialogue(message: Message) -> None:
    metrics.bot.messages_processed += 1
    session_id = await _get_session_id(message)
    if not session_id:
        await message.answer("Сессия не найдена. Запустите /start.")
        return
    state = await process_turn(session_id, message.text or "")
    await message.answer(state.transcript[-1]["text"])


async def main() -> None:
    if settings.telegram_bot_token.startswith("123456"):
        print("Placeholder TELEGRAM_BOT_TOKEN detected. Skipping bot start.")
        return

    bot = Bot(
        token=settings.telegram_bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )

    # Wire alert manager so it can send Telegram messages to admin
    alert_manager.set_bot(bot, settings.admin_chat_id)
    metrics.bot.startup_time = time.time()

    # Run startup health check before polling begins
    from bot.telegram_integration import get_dialog_manager
    dialog_manager = get_dialog_manager()

    health = await run_all_checks(
        ollama_url=settings.ollama_base_url,
        bot_token=settings.telegram_bot_token,
        dialog_manager=dialog_manager,
    )

    any_failed = any(not r.ok for r in health)
    header = "Bot started - DEGRADED" if any_failed else "Bot started - ALL OK"
    startup_text = f"{header}\n\n{format_status_message(health)}"
    await alert_manager.send_startup_report(startup_text)

    if any_failed:
        await alert_manager.send_alert(
            ALERT_STARTUP_DEGRADED,
            "Один или несколько компонентов не прошли проверку при старте."
        )

    # Start metrics persistence as background task
    asyncio.create_task(
        run_persistence_loop(settings.metrics_persist_interval_sec)
    )

    dp = Dispatcher()
    dp.include_router(router)
    await bot.set_my_commands(
        [
            BotCommand(command="start", description="Запустить практический сценарий"),
            BotCommand(command="demo", description="Показать демонстрационный сценарий"),
            BotCommand(command="complete", description="Завершить и получить оценку"),
            BotCommand(command="admin_status", description="Admin: статус системы"),
        ]
    )
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
