"""
Интеграция RAG системы с aiogram Telegram ботом.

Этот модуль связывает DialogManager из training_backend с Telegram ботом,
обеспечивая полнофункциональную практику с виртуальным пациентом.
"""

import logging
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict
import asyncio

from aiogram import Router, F
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import Message, CallbackQuery, InlineKeyboardMarkup, InlineKeyboardButton
from aiogram.filters.callback_data import CallbackData

from core.config import get_settings
from core.dialog_manager import DialogManager
from core.dialog_completion_detector import DialogCompletionDetector
from core.session_manager import SessionManager
from core.speech_recognition import SpeechRecognizer, build_speech_recognizer
from database.dialog_db import DialogDB
from services.scenario_judge import scenario_judge
from models.scenario import Scenario
from monitoring import metrics

logger = logging.getLogger(__name__)

# ============================================================================
# FSM States для RAG-диалога
# ============================================================================

class RAGState(StatesGroup):
    """Состояния для RAG-powered диалога с виртуальным пациентом."""
    selecting_scenario = State()  # Выбор сценария
    dialog_active = State()  # Активный диалог с пациентом
    viewing_feedback = State()  # Просмотр обратной связи


class ScenarioCallback(CallbackData, prefix="rag_scenario"):
    """Callback для выбора сценария."""
    scenario_id: str


class ActionCallback(CallbackData, prefix="rag_action"):
    """Callback для действий в диалоге."""
    action: str  # restart, new_scenario, back_to_menu, complete_dialog


# ============================================================================
# Глобальные компоненты RAG системы
# ============================================================================

_session_manager: Optional[SessionManager] = None
_dialog_manager: Optional[DialogManager] = None
_dialog_db: Optional[DialogDB] = None
_completion_detector: Optional[DialogCompletionDetector] = None
_speech_recognizer: Optional[SpeechRecognizer] = None


def get_dialog_manager() -> Optional[DialogManager]:
    """Return the initialized DialogManager instance (used by health checks)."""
    return _dialog_manager


def initialize_rag_components(
    db_path: Optional[str] = None,
) -> bool:
    """
    Инициализация RAG компонентов.

    Args:
        db_path: Путь к vidal_drugs.db (опционально)

    Returns:
        True если инициализация успешна, False если ошибка
    """
    global _session_manager, _dialog_manager, _dialog_db, _completion_detector, _speech_recognizer

    try:
        logger.info("Инициализация RAG компонентов...")

        # Определяем пути по умолчанию
        if db_path is None:
            db_path = str(Path(__file__).parent.parent / "database" / "vidal_drugs.db")

        # Получаем LLM конфигурацию из settings (читает .env и переменные окружения)
        _settings = get_settings()
        llm_api_type = _settings.llm_api_type
        llm_model = _settings.llm_model
        ollama_base_url = _settings.ollama_base_url

        # API ключ нужен только для GigaChat/OpenAI
        llm_api_key = None
        if llm_api_type == "gigachat":
            llm_api_key = os.getenv("GIGACHAT_CLIENT_SECRET")
            if not llm_api_key:
                logger.error("GIGACHAT_CLIENT_SECRET не найден в переменных окружения")
                return False
        elif llm_api_type == "openai":
            llm_api_key = os.getenv("OPENAI_API_KEY")
            if not llm_api_key:
                logger.error("OPENAI_API_KEY не найден в переменных окружения")
                return False

        logger.info(f"LLM конфигурация: type={llm_api_type}, model={llm_model}")

        # Инициализация менеджеров
        # sessions_dir обеспечивает персистентность сессий между перезапусками бота
        sessions_dir = Path(__file__).resolve().parent.parent / "data" / "sessions"
        _session_manager = SessionManager(sessions_dir=sessions_dir)
        _dialog_manager = DialogManager(
            db_path=db_path,
            llm_api_key=llm_api_key,
            llm_api_type=llm_api_type,
            llm_model=llm_model,
            ollama_base_url=ollama_base_url
        )
        _dialog_db = DialogDB()
        _completion_detector = DialogCompletionDetector()

        # Инициализация распознавания речи
        recognizer, stt_err = build_speech_recognizer(get_settings())
        if stt_err:
            logger.warning("STT недоступен: %s", stt_err)
        _speech_recognizer = recognizer
        if recognizer:
            logger.info("Распознавание речи инициализировано.")

        logger.info("RAG компоненты успешно инициализированы")
        return True

    except Exception as e:
        logger.error(f"Ошибка инициализации RAG компонентов: {e}", exc_info=True)
        return False


# ============================================================================
# Stub для создания сценариев (TODO: заменить на динамическую генерацию)
# ============================================================================

def _create_stub_scenario(topic_id: str) -> Optional[Scenario]:
    """
    Создаёт временный сценарий для заданной темы.
    TODO: Заменить на динамическую генерацию через LLM + БД.
    """
    from models.scenario import (
        MedicalProfile, PatientDemographics, Gender,
        BehavioralProfile, EducationalMetadata, DifficultyLevel
    )

    stubs = {
        "orvi": {
            "scenario_id": "orvi_dynamic",
            "title": "ОРВИ - динамический сценарий",
            "medical_profile": MedicalProfile(
                diagnosis="ОРВИ",
                main_symptoms=["температура 38.5°C", "насморк", "головная боль"],
                patient_demographics=PatientDemographics(age=30, gender=Gender.FEMALE),
            ),
            "behavioral_profile": BehavioralProfile(),
            "educational_metadata": EducationalMetadata(
                difficulty_level=DifficultyLevel.BEGINNER,
                expected_recommendations=["жаропонижающее", "сосудосуживающие капли", "обильное питьё"],
            ),
        },
        "headache": {
            "scenario_id": "headache_dynamic",
            "title": "Головная боль - динамический сценарий",
            "medical_profile": MedicalProfile(
                diagnosis="Головная боль напряжения",
                main_symptoms=["головная боль давящего характера", "усталость"],
                patient_demographics=PatientDemographics(age=35, gender=Gender.MALE),
            ),
            "behavioral_profile": BehavioralProfile(),
            "educational_metadata": EducationalMetadata(
                difficulty_level=DifficultyLevel.BEGINNER,
                expected_recommendations=["анальгетик", "отдых", "при частых болях — обратиться к врачу"],
            ),
        },
        "allergy": {
            "scenario_id": "allergy_dynamic",
            "title": "Сезонная аллергия - динамический сценарий",
            "medical_profile": MedicalProfile(
                diagnosis="Сезонный аллергический ринит",
                main_symptoms=["чихание", "заложенность носа", "слезоточивость"],
                patient_demographics=PatientDemographics(age=28, gender=Gender.FEMALE),
            ),
            "behavioral_profile": BehavioralProfile(),
            "educational_metadata": EducationalMetadata(
                difficulty_level=DifficultyLevel.INTERMEDIATE,
                expected_recommendations=["антигистаминный препарат", "назальный спрей", "ограничение контакта с аллергеном"],
            ),
        },
    }

    stub_data = stubs.get(topic_id)
    if not stub_data:
        return None

    return Scenario(**stub_data)


# ============================================================================
# Router для RAG handlers
# ============================================================================

rag_router = Router()


@rag_router.message(Command("rag_practice"))
async def cmd_rag_practice(message: Message, state: FSMContext):
    """
    Команда /rag_practice - начать практику с RAG системой.
    Сценарии генерируются динамически через LLM + БД.
    """
    # Проверка инициализации
    if not _dialog_manager:
        await message.answer(
            "Система RAG не инициализирована.\n"
            "Пожалуйста, свяжитесь с администратором."
        )
        return

    # TODO: Заменить на динамическую генерацию сценариев через LLM + БД
    # Пока предлагаем выбор по теме
    topics = [
        {"id": "orvi", "title": "ОРВИ", "difficulty": "beginner"},
        {"id": "headache", "title": "Головная боль", "difficulty": "beginner"},
        {"id": "allergy", "title": "Аллергия", "difficulty": "intermediate"},
    ]

    keyboard = []
    for topic in topics:
        button_text = f"{topic['title']} - {topic['difficulty']}"
        keyboard.append([
            InlineKeyboardButton(
                text=button_text,
                callback_data=ScenarioCallback(scenario_id=topic['id']).pack()
            )
        ])

    markup = InlineKeyboardMarkup(inline_keyboard=keyboard)

    await message.answer(
        "*Практика с виртуальным пациентом (RAG система)*\n\n"
        "Выберите тему для практики:\n\n"
        "*Как это работает:*\n"
        "- Виртуальный пациент описывает свои симптомы\n"
        "- Вы задаёте вопросы и рекомендуете препараты\n"
        "- Система оценивает ваши рекомендации на основе медицинской базы данных\n"
        "- В конце вы получите детальную обратную связь",
        reply_markup=markup,
        parse_mode="Markdown"
    )

    await state.set_state(RAGState.selecting_scenario)


@rag_router.callback_query(ScenarioCallback.filter(), RAGState.selecting_scenario)
async def process_scenario_selection(
    callback: CallbackQuery,
    callback_data: ScenarioCallback,
    state: FSMContext
):
    """
    Обработка выбора сценария.
    """
    scenario_id = callback_data.scenario_id
    user_id = str(callback.from_user.id)

    # TODO: Генерация сценария через LLM + БД вместо загрузки из файлов
    scenario = _create_stub_scenario(scenario_id)
    if not scenario:
        await callback.message.answer("Ошибка создания сценария")
        await callback.answer()
        return

    # Создаём сессию
    _session_manager.create_session(
        user_id=user_id,
        scenario_id=scenario_id
    )
    metrics.record_session_start()

    # Формируем первое сообщение пациента из симптомов (без вызова LLM)
    scenario_generated_at = datetime.now().isoformat()
    symptoms = scenario.medical_profile.main_symptoms
    if symptoms:
        symptoms_str = ", ".join(symptoms[:3])
        opening_message = f"Здравствуйте. У меня {symptoms_str}. Посоветуйте что-нибудь, пожалуйста."
    else:
        opening_message = "Здравствуйте, мне нужна помощь."

    # Добавляем в историю
    _session_manager.add_patient_message(user_id, opening_message)

    # Сохраняем сценарий в состояние
    first_turn_meta = {
        'role': 'patient',
        'llm_response_ms': 0,
        'confidence': None,
        'tokens_used': None,
        'retrieved_drugs_count': 0,
        'model': None,
    }
    await state.update_data(
        scenario_id=scenario_id,
        message_count=0,
        scenario_generated_at=scenario_generated_at,
        turn_meta=[first_turn_meta],
    )

    # Отправляем начальное сообщение пациента
    await callback.message.edit_text(
        f"*Сценарий: {scenario.title}*\n"
        f"Сложность: {scenario.educational_metadata.difficulty_level.value}\n\n"
        f"*Пациент:* {opening_message}\n\n"
        f"Введите ваш ответ как фармацевт:",
        parse_mode="Markdown"
    )

    await state.set_state(RAGState.dialog_active)
    await callback.answer()


@rag_router.message(RAGState.dialog_active)
async def process_dialog_message(message: Message, state: FSMContext):
    """Обработка текстового сообщения фармацевта в активном диалоге."""
    await _process_dialog_input(message.text or "", message, state)


async def _process_dialog_input(pharmacist_message: str, message: Message, state: FSMContext):
    """Основная логика обработки хода фармацевта (текст или расшифровка голоса)."""
    user_id = str(message.from_user.id)

    # Получаем данные состояния
    data = await state.get_data()
    message_count = data.get('message_count', 0)
    scenario_id = data.get('scenario_id')

    # Получаем сценарий и сессию
    scenario = _create_stub_scenario(scenario_id)
    session = _session_manager.get_session(user_id)

    if not scenario or not session:
        await message.answer("❌ Ошибка: сессия не найдена")
        return

    # Добавляем сообщение студента
    _session_manager.add_student_message(user_id, pharmacist_message)
    metrics.bot.messages_processed += 1
    metrics.record_turn()

    # Загружаем накопленные метаданные по ходам
    turn_meta = data.get('turn_meta', [])
    turn_meta.append({
        'role': 'student',
        'llm_response_ms': None,
        'confidence': None,
        'tokens_used': None,
        'retrieved_drugs_count': None,
        'model': None,
    })

    # Получаем историю диалога
    dialog_history = _session_manager.get_dialog_history(user_id)

    # Генерируем ответ пациента (с замером времени)
    _t0 = time.monotonic()
    dialog_response = await _dialog_manager.generate_patient_response(
        scenario=scenario,
        student_message=pharmacist_message,
        dialog_history=dialog_history
    )
    llm_ms = round((time.monotonic() - _t0) * 1000)

    # Обновляем счётчик сообщений
    message_count += 1

    # Проверяем статус
    if not dialog_response.success:
        await state.update_data(message_count=message_count, turn_meta=turn_meta)
        await message.answer(
            f"❌ Ошибка: {dialog_response.error_message}"
        )
        return

    # Добавляем ответ пациента в историю
    _session_manager.add_patient_message(user_id, dialog_response.patient_response)

    # Получаем полную историю для анализа
    full_history = _session_manager.get_dialog_history(user_id)

    # Проверяем естественное завершение диалога
    completion_check = _completion_detector.is_dialog_complete(
        patient_response=dialog_response.patient_response,
        dialog_history=full_history,
        min_turns=3  # Минимум 3 реплики
    )

    # Сохраняем метаданные хода пациента
    turn_meta.append({
        'role': 'patient',
        'llm_response_ms': llm_ms,
        'confidence': completion_check['confidence'],
        'tokens_used': dialog_response.metadata.get('tokens_used') if dialog_response.metadata else None,
        'retrieved_drugs_count': dialog_response.retrieved_drugs_count,
        'model': dialog_response.metadata.get('model') if dialog_response.metadata else None,
    })
    await state.update_data(message_count=message_count, turn_meta=turn_meta)

    # Максимальная защита от бесконечных диалогов
    MAX_TURNS = 20
    force_complete = message_count >= MAX_TURNS

    # Решение о завершении
    should_complete = completion_check['is_complete'] or force_complete

    if should_complete:
        metrics.record_session_end()
        # Диалог завершён - сохраняем лог
        try:
            # Извлекаем препараты из метаданных (если есть)
            retrieved_drugs = []
            if dialog_response.metadata and 'retrieved_drugs' in dialog_response.metadata:
                retrieved_drugs = dialog_response.metadata['retrieved_drugs']

            # Оценка диалога
            try:
                eval_result = await scenario_judge.judge(
                    dialog_history=full_history,
                    scenario=scenario,
                )
                evaluation_dict = {
                    'total_score': eval_result.total_score,
                    'grade': eval_result.grade,
                    'criteria': {
                        'block_a': {
                            'name': 'Медицинская корректность',
                            'score': eval_result.block_a.score / 2,
                            'weight': 0.7,
                            'details': ', '.join(eval_result.block_a.error_types) or 'ок',
                        },
                        'block_b': {
                            'name': 'Коммерческая эффективность',
                            'score': float(eval_result.block_b.score),
                            'weight': 0.3,
                            'details': 'аналог предложен' if eval_result.block_b.alternative_offered else 'аналог не предложен',
                        },
                    },
                    'recommendations': eval_result.recommendations,
                }
            except Exception as eval_err:
                logger.warning(f"Ошибка оценки диалога: {eval_err}", exc_info=True)
                eval_result = None
                evaluation_dict = None

            # Сохраняем диалог
            dialog_id = _dialog_db.save_dialog(
                user_id=user_id,
                scenario_id=scenario_id,
                scenario_title=scenario.title,
                dialog_history=full_history,
                retrieved_drugs=retrieved_drugs,
                evaluation=evaluation_dict,
                metadata={
                    'platform': 'telegram',
                    'total_messages': message_count,
                    'difficulty': scenario.educational_metadata.difficulty_level.value,
                    'completion_reason': 'forced' if force_complete else 'natural',
                    'completion_confidence': completion_check['confidence'],
                    'completion_outcome': completion_check.get('outcome', 'unknown'),
                    'completion_signals': completion_check['signals']
                },
                turn_metadata=turn_meta,
                scenario_generated_at=data.get('scenario_generated_at'),
            )
            logger.info(f"Диалог сохранён в БД: id={dialog_id}")
        except Exception as e:
            logger.error(f"Ошибка при сохранении диалога: {e}", exc_info=True)

        # Формируем feedback
        if force_complete:
            outcome_emoji = "⏱️"
            outcome_text = f"Достигнут лимит реплик ({MAX_TURNS})"
        else:
            outcome_mapping = {
                'purchase': ('💰', 'Покупка совершена'),
                'refusal': ('🤔', 'Клиент отказался от покупки'),
                'leave': ('👋', 'Клиент ушёл без покупки'),
                'ongoing': ('🔄', 'Неожиданное завершение')
            }
            outcome_emoji, outcome_desc = outcome_mapping.get(
                completion_check['outcome'],
                ('✅', 'Диалог завершён')
            )
            outcome_text = f"{outcome_emoji} {outcome_desc}"

        if eval_result:
            recs_text = "\n".join(
                f"  • {r}" for r in eval_result.recommendations
            )
            feedback_text = (
                f"*{outcome_text}*\n\n"
                f"💬 Реплик: {message_count}\n\n"
                f"{eval_result.feedback_text}\n\n"
                f"💡 *Рекомендации:*\n{recs_text}"
            )
        else:
            feedback_text = (
                f"*{outcome_text}*\n\n"
                f"💬 Реплик: {message_count}\n"
                f"📊 Диалог сохранён для анализа."
            )

        # Клавиатура для действий после завершения
        keyboard = [
            [InlineKeyboardButton(
                text="🔄 Повторить этот сценарий",
                callback_data=ActionCallback(action="restart").pack()
            )],
            [InlineKeyboardButton(
                text="📚 Выбрать другой сценарий",
                callback_data=ActionCallback(action="new_scenario").pack()
            )],
            [InlineKeyboardButton(
                text="🏠 Главное меню",
                callback_data=ActionCallback(action="back_to_menu").pack()
            )]
        ]

        await message.answer(
            f"✅ *Диалог завершён!*\n\n{feedback_text}",
            reply_markup=InlineKeyboardMarkup(inline_keyboard=keyboard),
            parse_mode="Markdown"
        )

        await state.set_state(RAGState.viewing_feedback)

    else:
        # Диалог продолжается - добавляем кнопку завершения
        keyboard = InlineKeyboardMarkup(inline_keyboard=[
            [InlineKeyboardButton(
                text="✅ Завершить диалог",
                callback_data=ActionCallback(action="complete_dialog").pack()
            )]
        ])

        await message.answer(
            f"*Пациент:* {dialog_response.patient_response}\n\n"
            f"💬 Реплик: {message_count} | Confidence: {completion_check['confidence']:.0%}",
            reply_markup=keyboard,
            parse_mode="Markdown"
        )


@rag_router.message(F.voice, RAGState.dialog_active)
async def handle_voice_message(message: Message, state: FSMContext):
    """Обработка голосового сообщения в активном диалоге."""
    if _speech_recognizer is None:
        await message.reply("Голосовые сообщения недоступны — распознавание речи не настроено.")
        return

    voice = message.voice
    file = await message.bot.get_file(voice.file_id)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        ogg_path = tmp / f"{voice.file_id}.ogg"
        await message.bot.download_file(file.file_path, ogg_path)
        # faster-whisper decodes OGG/Opus via PyAV — no system ffmpeg required
        transcript = await _speech_recognizer.transcribe(ogg_path)

    if not transcript:
        await message.reply("Не удалось распознать речь, попробуйте ещё раз.")
        return

    await message.reply(f"<i>Распознано: {transcript}</i>", parse_mode="HTML")
    await _process_dialog_input(transcript, message, state)


@rag_router.callback_query(ActionCallback.filter(), RAGState.dialog_active)
async def process_manual_completion(
    callback: CallbackQuery,
    callback_data: ActionCallback,
    state: FSMContext
):
    """
    Обработка ручного завершения диалога студентом.
    """
    if callback_data.action != "complete_dialog":
        await callback.answer("Неизвестное действие")
        return

    user_id = str(callback.from_user.id)
    data = await state.get_data()
    scenario_id = data.get('scenario_id')
    message_count = data.get('message_count', 0)

    metrics.record_session_end()

    # Получаем сценарий
    scenario = _create_stub_scenario(scenario_id)

    # Сохраняем диалог
    try:
        full_history = _session_manager.get_dialog_history(user_id)

        dialog_id = _dialog_db.save_dialog(
            user_id=user_id,
            scenario_id=scenario_id,
            scenario_title=scenario.title,
            dialog_history=full_history,
            retrieved_drugs=[],
            evaluation=None,
            metadata={
                'platform': 'telegram',
                'total_messages': message_count,
                'difficulty': scenario.educational_metadata.difficulty_level.value,
                'completion_reason': 'manual',
                'completion_outcome': 'manual_student',
                'completion_confidence': 1.0,
                'completion_signals': ['Студент завершил диалог вручную']
            },
            turn_metadata=data.get('turn_meta'),
            scenario_generated_at=data.get('scenario_generated_at'),
        )
        logger.info(f"Диалог завершён вручную: id={dialog_id}")
    except Exception as e:
        logger.error(f"Ошибка при сохранении диалога: {e}", exc_info=True)

    # Показываем результат
    feedback_text = (
        f"*✅ Диалог завершён студентом*\n\n"
        f"💬 Реплик: {message_count}\n\n"
        f"💡 Вы самостоятельно завершили консультацию.\n"
        f"Диалог сохранён для анализа!"
    )

    keyboard = [
        [InlineKeyboardButton(
            text="🔄 Повторить этот сценарий",
            callback_data=ActionCallback(action="restart").pack()
        )],
        [InlineKeyboardButton(
            text="📚 Выбрать другой сценарий",
            callback_data=ActionCallback(action="new_scenario").pack()
        )],
        [InlineKeyboardButton(
            text="🏠 Главное меню",
            callback_data=ActionCallback(action="back_to_menu").pack()
        )]
    ]

    await callback.message.edit_text(
        feedback_text,
        reply_markup=InlineKeyboardMarkup(inline_keyboard=keyboard),
        parse_mode="Markdown"
    )

    await state.set_state(RAGState.viewing_feedback)
    await callback.answer()


@rag_router.callback_query(ActionCallback.filter(), RAGState.viewing_feedback)
async def process_action(
    callback: CallbackQuery,
    callback_data: ActionCallback,
    state: FSMContext
):
    """
    Обработка действий после завершения диалога.
    """
    action = callback_data.action
    user_id = str(callback.from_user.id)

    if action == "restart":
        # Перезапустить текущий сценарий
        data = await state.get_data()
        scenario_id = data.get('scenario_id')

        scenario = _create_stub_scenario(scenario_id)

        # Пересоздаём сессию
        _session_manager.clear_session(user_id)
        _session_manager.create_session(user_id, scenario_id)

        # Формируем первое сообщение из симптомов (без вызова LLM)
        symptoms = scenario.medical_profile.main_symptoms
        if symptoms:
            symptoms_str = ", ".join(symptoms[:3])
            opening_message = f"Здравствуйте. У меня {symptoms_str}. Посоветуйте что-нибудь, пожалуйста."
        else:
            opening_message = "Здравствуйте, мне нужна помощь."

        _session_manager.add_patient_message(user_id, opening_message)

        await state.update_data(message_count=0, turn_meta=[{
            'role': 'patient', 'llm_response_ms': 0, 'confidence': None,
            'tokens_used': None, 'retrieved_drugs_count': 0, 'model': None,
        }])

        await callback.message.edit_text(
            f"*Сценарий перезапущен*\n\n"
            f"*Пациент:* {opening_message}\n\n"
            f"Введите ваш ответ:",
            parse_mode="Markdown"
        )

        await state.set_state(RAGState.dialog_active)

    elif action == "new_scenario":
        # Вернуться к выбору сценария
        await cmd_rag_practice(callback.message, state)

    elif action == "back_to_menu":
        # Выход в главное меню
        await callback.message.edit_text(
            "👋 Практика завершена. Используйте /rag_practice для новой сессии."
        )
        await state.clear()

    await callback.answer()


# ============================================================================
# Вспомогательные функции
# ============================================================================

def format_evaluation_feedback(evaluation: Dict) -> str:
    """
    Форматирует обратную связь из evaluation для отображения пользователю.

    Args:
        evaluation: Словарь с результатами оценки

    Returns:
        Отформатированный текст обратной связи
    """
    overall_score = evaluation.get('overall_score', 0)

    # Эмодзи на основе балла
    if overall_score >= 90:
        emoji = "🌟"
        grade = "Отлично!"
    elif overall_score >= 75:
        emoji = "✅"
        grade = "Хорошо"
    elif overall_score >= 60:
        emoji = "⚠️"
        grade = "Удовлетворительно"
    else:
        emoji = "❌"
        grade = "Требуется улучшение"

    feedback_parts = [
        f"{emoji} *{grade}*",
        f"*Общий балл:* {overall_score}/100\n"
    ]

    # Детали по категориям
    categories = evaluation.get('categories', {})

    feedback_parts.append("*📊 Оценка по категориям:*")

    for category, details in categories.items():
        score = details.get('score', 0)
        weight = details.get('weight', 0)

        # Иконка на основе балла
        if score >= 80:
            icon = "✅"
        elif score >= 60:
            icon = "⚠️"
        else:
            icon = "❌"

        feedback_parts.append(
            f"{icon} _{category}_: {score}/100 (вес {weight}%)"
        )

    # Комментарии
    comments = evaluation.get('comments', [])
    if comments:
        feedback_parts.append("\n*💡 Комментарии:*")
        for comment in comments:
            feedback_parts.append(f"• {comment}")

    # Рекомендации
    recommendations = evaluation.get('recommendations', [])
    if recommendations:
        feedback_parts.append("\n*📝 Рекомендации:*")
        for rec in recommendations:
            feedback_parts.append(f"• {rec}")

    return "\n".join(feedback_parts)


# ============================================================================
# Команда для тестирования RAG системы
# ============================================================================

@rag_router.message(Command("rag_test"))
async def cmd_rag_test(message: Message):
    """
    Команда /rag_test - проверка работоспособности RAG системы.
    """
    status_parts = []

    # Проверка SessionManager
    if _session_manager:
        active_sessions = len(_session_manager.sessions)
        status_parts.append(f"SessionManager: {active_sessions} активных сессий")
    else:
        status_parts.append("SessionManager: не инициализирован")

    # Проверка DialogManager
    if _dialog_manager:
        status_parts.append("DialogManager: инициализирован")
    else:
        status_parts.append("DialogManager: не инициализирован")

    # Проверка DialogDB
    if _dialog_db:
        status_parts.append("DialogDB: инициализирован")
    else:
        status_parts.append("DialogDB: не инициализирован")

    await message.answer(
        "*🔍 Статус RAG системы:*\n\n" + "\n".join(status_parts),
        parse_mode="Markdown"
    )
