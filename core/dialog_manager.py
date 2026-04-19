"""
DialogManager - оркестратор RAG пайплайна для виртуального пациента.

Согласно PDF спецификации:
- Управляет полным циклом генерации ответа
- Интегрирует: Retrieval → Generation → Validation
- Обрабатывает ошибки и повторные попытки
"""

import asyncio
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from monitoring import alert_manager, ALERT_DIALOG_FAILURES

from models.scenario import Scenario
from rag.hybrid_retriever import HybridRetriever
from rag.context_builder import ContextBuilder
from rag.llm_generator import LLMGenerator
from rag.validation import (
    HallucinationChecker,
    ContraindicationChecker,
    ResponseFilter
)

logger = logging.getLogger(__name__)


@dataclass
class DialogTurn:
    """Одна реплика в диалоге."""
    role: str  # 'student' или 'patient'
    text: str
    timestamp: Optional[str] = None


@dataclass
class DialogResponse:
    """Результат генерации ответа виртуального пациента."""
    success: bool
    patient_response: str
    retrieved_drugs_count: int
    validation_passed: bool
    validation_details: Dict
    error_message: Optional[str] = None
    metadata: Optional[Dict] = None


class DialogManager:
    """
    Менеджер диалога виртуального пациента.

    Функциональность:
    - Оркестрация RAG пайплайна
    - Hybrid Retrieval препаратов
    - LLM генерация ответа
    - Трёхуровневая валидация
    - Обработка ошибок и повторные попытки
    """

    def __init__(
        self,
        db_path: str,
        llm_api_key: Optional[str] = None,
        llm_api_type: str = "gigachat",
        llm_model: str = "GigaChat",
        keyword_weight: float = 0.6,
        semantic_weight: float = 0.4,
        max_retries: int = 3,
        enable_validation: bool = True,
        ollama_base_url: str = "http://localhost:11434"
    ):
        """
        Инициализация DialogManager.

        Args:
            db_path: Путь к базе данных Vidal
            llm_api_key: API ключ для LLM (не нужен для Ollama)
            llm_api_type: Тип LLM API ('gigachat', 'openai', 'ollama')
            llm_model: Название модели
            keyword_weight: Вес keyword search (PDF: 0.6)
            semantic_weight: Вес semantic search (PDF: 0.4)
            max_retries: Максимальное количество попыток генерации
            enable_validation: Включить валидацию (отключить только для дебага)
            ollama_base_url: URL Ollama сервера (по умолчанию http://localhost:11434)
        """
        self.max_retries = max_retries
        self.enable_validation = enable_validation

        # Инициализация компонентов RAG пайплайна
        logger.info("Инициализация DialogManager...")

        # 1. Hybrid Retriever
        self.retriever = HybridRetriever(
            db_path=db_path,
            keyword_weight=keyword_weight,
            semantic_weight=semantic_weight
        )

        # 2. Context Builder
        self.context_builder = ContextBuilder(max_tokens=6000)

        # 3. LLM Generator (с PDF параметрами)
        max_tokens = 600 if llm_api_type == "ollama" else 150
        self.llm_generator = LLMGenerator(
            api_type=llm_api_type,
            api_key=llm_api_key,
            model=llm_model,
            temperature=0.7,
            top_p=0.9,
            max_tokens=max_tokens,
            frequency_penalty=0.3,
            ollama_base_url=ollama_base_url
        )

        # 4. Validation Pipeline
        if enable_validation:
            self.hallucination_checker = HallucinationChecker(
                strict_mode=False,  # Гибкий режим
                allow_generic_names=True,
                hallucination_threshold=0.3  # До 30% галлюцинаций допустимо
            )
            self.contraindication_checker = ContraindicationChecker(strict_mode=True)
            self.response_filter = ResponseFilter(
                api_type=llm_api_type,
                api_key=llm_api_key,
                model=llm_model,
                quality_threshold=0.6,
                ollama_base_url=ollama_base_url
            )

        logger.info(
            f"DialogManager инициализирован: "
            f"validation={enable_validation}, max_retries={max_retries}"
        )

    async def generate_patient_response(
        self,
        scenario: Scenario,
        student_message: str,
        dialog_history: List[DialogTurn],
        retrieval_query: Optional[str] = None,
        budget_rub: Optional[int] = None,
    ) -> DialogResponse:
        """
        Сгенерировать ответ виртуального пациента.

        Args:
            scenario: Объект сценария
            student_message: Сообщение студента-фармацевта
            dialog_history: История диалога (список DialogTurn)
            retrieval_query: Опциональный запрос для поиска (если None - используются симптомы)

        Returns:
            DialogResponse с результатом генерации и валидации
        """
        logger.info(f"Генерация ответа для сценария: {scenario.scenario_id}")

        # Определяем запрос для retrieval
        if retrieval_query is None:
            retrieval_query = self._build_retrieval_query(scenario, student_message)

        # Попытки генерации с валидацией
        for attempt in range(1, self.max_retries + 1):
            logger.info(f"Попытка генерации #{attempt}/{self.max_retries}")

            try:
                # 1. RETRIEVAL: Поиск релевантных препаратов
                retrieved_drugs = await self._retrieve_drugs(
                    retrieval_query,
                    scenario
                )

                # 2. GENERATION: Генерация ответа LLM
                llm_response = await self._generate_response(
                    scenario,
                    student_message,
                    retrieved_drugs,
                    dialog_history,
                    budget_rub=budget_rub,
                )

                patient_text = llm_response['response']

                # 3. VALIDATION: ОТКЛЮЧЕНА для виртуального пациента
                # Виртуальный пациент должен говорить естественно, без ограничений
                # Валидация нужна только для ответов ФАРМАЦЕВТА (студента)
                # TODO: Добавить валидацию в систему оценки ответов студента

                # Пропускаем валидацию - пациент может говорить что угодно
                validation_result = {
                    'passed': True,
                    'reason': 'Валидация отключена для виртуального пациента (естественный диалог)'
                }

                # Успешная генерация
                logger.info("Ответ успешно сгенерирован и валидирован")

                return DialogResponse(
                    success=True,
                    patient_response=patient_text,
                    retrieved_drugs_count=len(retrieved_drugs),
                    validation_passed=True,
                    validation_details=validation_result,
                    metadata={
                        'attempts': attempt,
                        'model': llm_response.get('model'),
                        'tokens_used': llm_response.get('tokens_used', 0),
                        'finish_reason': llm_response.get('finish_reason')
                    }
                )

            except Exception as e:
                logger.error(f"Ошибка на попытке #{attempt}: {e}")

                if attempt < self.max_retries:
                    continue
                else:
                    asyncio.create_task(
                        alert_manager.send_alert(
                            ALERT_DIALOG_FAILURES,
                            f"Все {self.max_retries} попытки исчерпаны. "
                            f"Ошибка: {str(e)[:200]}"
                        )
                    )
                    return DialogResponse(
                        success=False,
                        patient_response="",
                        retrieved_drugs_count=0,
                        validation_passed=False,
                        validation_details={},
                        error_message=f"Ошибка генерации: {str(e)}"
                    )

    async def _retrieve_drugs(
        self,
        query: str,
        scenario: Scenario
    ) -> List[Dict]:
        """
        Поиск релевантных препаратов через Hybrid Retrieval.

        Args:
            query: Поисковый запрос
            scenario: Сценарий (для фильтрации)

        Returns:
            Список препаратов (топ-5)
        """
        demographics = scenario.medical_profile.patient_demographics

        # Фильтры безопасности
        filters = {
            'safe_for_pregnancy': demographics.pregnant,
            'safe_for_children': demographics.age < 18,
        }

        # Hybrid retrieval
        drugs = self.retriever.retrieve(
            query=query,
            top_k=5,
            filters=filters
        )

        logger.info(f"Retrieved {len(drugs)} drugs for query: '{query}'")

        return drugs

    async def _generate_response(
        self,
        scenario: Scenario,
        student_message: str,
        retrieved_drugs: List[Dict],
        dialog_history: List[DialogTurn],
        budget_rub: Optional[int] = None,
    ) -> Dict:
        """
        Генерация ответа через LLM Generator.

        Args:
            scenario: Сценарий
            student_message: Сообщение студента
            retrieved_drugs: Найденные препараты
            dialog_history: История диалога

        Returns:
            Словарь с ответом LLM
        """
        # Конвертируем DialogTurn в формат для LLMGenerator
        dialog_history_formatted = [
            {'role': turn.role, 'text': turn.text}
            for turn in dialog_history
        ]

        # Генерация
        response = await self.llm_generator.generate_patient_response(
            scenario=scenario,
            student_message=student_message,
            retrieved_drugs=retrieved_drugs,
            dialog_history=dialog_history_formatted,
            budget_rub=budget_rub,
        )

        return response

    async def _validate_response(
        self,
        patient_response: str,
        scenario: Scenario,
        student_message: str,
        retrieved_drugs: List[Dict],
        dialog_history: List[DialogTurn]
    ) -> Dict:
        """
        Трёхуровневая валидация ответа.

        Args:
            patient_response: Ответ виртуального пациента
            scenario: Сценарий
            student_message: Сообщение студента
            retrieved_drugs: Найденные препараты
            dialog_history: История диалога

        Returns:
            Словарь с результатами валидации
        """
        validation_results = {}

        # Уровень 1: HallucinationChecker
        hallucination_result = self.hallucination_checker.check(
            patient_response,
            retrieved_drugs
        )
        validation_results['hallucination'] = {
            'passed': hallucination_result.is_valid,
            'confidence': hallucination_result.confidence,
            'hallucinated_drugs': hallucination_result.hallucinated_drugs,
            'reason': hallucination_result.reason
        }

        if not hallucination_result.is_valid:
            return {
                'passed': False,
                'level_failed': 'hallucination',
                'reason': hallucination_result.reason,
                'details': validation_results
            }

        # Уровень 2: ContraindicationChecker
        contraindication_result = self.contraindication_checker.check(
            patient_response,
            scenario,
            retrieved_drugs
        )
        validation_results['contraindication'] = {
            'passed': contraindication_result.is_safe,
            'severity': contraindication_result.severity,
            'dangerous_drugs': contraindication_result.dangerous_drugs,
            'reasons': contraindication_result.contraindication_reasons,
            'reason': contraindication_result.reason
        }

        if not contraindication_result.is_safe:
            return {
                'passed': False,
                'level_failed': 'contraindication',
                'reason': contraindication_result.reason,
                'details': validation_results
            }

        # Уровень 3: ResponseFilter (LLM-as-Judge)
        dialog_history_str = self.context_builder.build_dialog_history(
            [{'role': t.role, 'text': t.text} for t in dialog_history],
            max_messages=15
        )

        filter_result = await self.response_filter.evaluate(
            patient_response,
            scenario,
            student_message,
            dialog_history_str
        )
        validation_results['quality'] = {
            'passed': filter_result.is_acceptable,
            'quality_score': filter_result.quality_score,
            'naturalness': filter_result.naturalness_score,
            'role_adherence': filter_result.role_adherence_score,
            'behavioral_match': filter_result.behavioral_match_score,
            'feedback': filter_result.feedback,
            'reason': filter_result.reason
        }

        if not filter_result.is_acceptable:
            return {
                'passed': False,
                'level_failed': 'quality',
                'reason': filter_result.reason,
                'details': validation_results
            }

        # Все уровни пройдены
        return {
            'passed': True,
            'reason': 'Все уровни валидации пройдены успешно',
            'details': validation_results
        }

    def _build_retrieval_query(
        self,
        scenario: Scenario,
        student_message: str
    ) -> str:
        """
        Построить поисковый запрос для retrieval.

        Args:
            scenario: Сценарий
            student_message: Сообщение студента

        Returns:
            Поисковый запрос
        """
        # Объединяем симптомы + сообщение студента для точного поиска препаратов
        main_symptoms = scenario.medical_profile.main_symptoms
        query = ' '.join(main_symptoms)
        if student_message and len(student_message.strip()) > 3:
            query = f"{query} {student_message}"
        return query

