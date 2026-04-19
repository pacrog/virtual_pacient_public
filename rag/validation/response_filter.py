"""
ResponseFilter - LLM-as-Judge для оценки качества ответа.

Согласно PDF спецификации (раздел 6.3):
- Третий уровень валидации после Hallucination и Contraindication
- Использует LLM для оценки качества ответа пациента
- Проверяет: естественность, соответствие роли, поведенческому профилю
- Оценивает от 0 до 1
"""

import logging
from typing import Dict, Optional
from dataclasses import dataclass
import httpx

from models.scenario import Scenario

logger = logging.getLogger(__name__)


@dataclass
class ResponseFilterResult:
    """Результат оценки качества ответа."""
    is_acceptable: bool
    quality_score: float  # 0.0 - 1.0
    naturalness_score: float  # 0.0 - 1.0
    role_adherence_score: float  # 0.0 - 1.0
    behavioral_match_score: float  # 0.0 - 1.0
    feedback: str
    reason: str


class ResponseFilter:
    """
    LLM-as-Judge для оценки качества ответа виртуального пациента.

    Функциональность:
    - Оценка естественности ответа
    - Проверка соответствия роли пациента
    - Проверка соответствия поведенческому профилю
    - Проверка длины ответа (должен быть кратким)
    - Итоговая оценка качества
    """

    def __init__(
        self,
        api_type: str = "gigachat",
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        model: str = "GigaChat",
        quality_threshold: float = 0.6,
        ollama_base_url: str = "http://localhost:11434"
    ):
        """
        Инициализация ResponseFilter.

        Args:
            api_type: Тип API ('gigachat', 'openai')
            api_key: API ключ для LLM
            endpoint: URL эндпоинта API
            model: Название модели
            quality_threshold: Минимальный порог качества (0.0 - 1.0)
        """
        self.api_type = api_type
        self.api_key = api_key
        self.model = model
        self.quality_threshold = quality_threshold

        # Ollama
        self.ollama_base_url = ollama_base_url

        # Установка эндпоинтов
        if api_type == "ollama":
            self.endpoint = None  # Ollama использует свой формат URL
        elif endpoint is None:
            if api_type == "gigachat":
                self.endpoint = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"
            elif api_type == "openai":
                self.endpoint = "https://api.openai.com/v1/chat/completions"
            else:
                raise ValueError(f"Неизвестный тип API: {api_type}")
        else:
            self.endpoint = endpoint

        logger.info(
            f"ResponseFilter инициализирован: {api_type}, threshold={quality_threshold}"
        )

    async def evaluate(
        self,
        llm_response: str,
        scenario: Scenario,
        student_message: str,
        dialog_history: Optional[str] = None
    ) -> ResponseFilterResult:
        """
        Оценить качество ответа виртуального пациента.

        Args:
            llm_response: Ответ от LLM (реплика пациента)
            scenario: Объект сценария
            student_message: Сообщение студента-фармацевта
            dialog_history: История диалога (опционально)

        Returns:
            ResponseFilterResult с оценками и обратной связью
        """
        # Быстрые проверки (без LLM)
        quick_check = self._quick_quality_check(llm_response)
        if not quick_check['passed']:
            return ResponseFilterResult(
                is_acceptable=False,
                quality_score=0.0,
                naturalness_score=0.0,
                role_adherence_score=0.0,
                behavioral_match_score=0.0,
                feedback=quick_check['reason'],
                reason=quick_check['reason']
            )

        # LLM-as-Judge оценка
        judge_prompt = self._build_judge_prompt(
            llm_response,
            scenario,
            student_message,
            dialog_history
        )

        try:
            judge_result = await self._call_judge_llm(judge_prompt)

            # Парсинг результата
            scores = self._parse_judge_response(judge_result)

            # Итоговая оценка
            quality_score = (
                scores['naturalness'] * 0.3 +
                scores['role_adherence'] * 0.4 +
                scores['behavioral_match'] * 0.3
            )

            is_acceptable = quality_score >= self.quality_threshold

            reason = self._build_reason(scores, is_acceptable, quality_score)

            return ResponseFilterResult(
                is_acceptable=is_acceptable,
                quality_score=quality_score,
                naturalness_score=scores['naturalness'],
                role_adherence_score=scores['role_adherence'],
                behavioral_match_score=scores['behavioral_match'],
                feedback=scores.get('feedback', ''),
                reason=reason
            )

        except Exception as e:
            logger.error(f"Ошибка при LLM-as-Judge оценке: {e}")
            # При ошибке — консервативно пропускаем
            return ResponseFilterResult(
                is_acceptable=True,
                quality_score=self.quality_threshold,
                naturalness_score=self.quality_threshold,
                role_adherence_score=self.quality_threshold,
                behavioral_match_score=self.quality_threshold,
                feedback=f"Ошибка оценки: {str(e)}",
                reason="LLM-as-Judge недоступен, ответ пропущен без оценки."
            )

    def _quick_quality_check(self, response: str) -> Dict:
        """
        Быстрая проверка качества без вызова LLM.

        Args:
            response: Ответ LLM

        Returns:
            Словарь {passed: bool, reason: str}
        """
        # Проверка 1: Непустой ответ
        if not response or len(response.strip()) < 10:
            return {
                'passed': False,
                'reason': 'Ответ слишком короткий (менее 10 символов).'
            }

        # Проверка 2: Не слишком длинный (>300 слов)
        words = response.split()
        if len(words) > 300:
            return {
                'passed': False,
                'reason': f'Ответ слишком длинный ({len(words)} слов, ожидается до 50).'
            }

        # Проверка 3: На русском языке (больше 50% кириллических символов)
        cyrillic_count = sum(1 for c in response if '\u0400' <= c <= '\u04FF')
        total_letters = sum(1 for c in response if c.isalpha())
        if total_letters > 0 and cyrillic_count / total_letters < 0.5:
            return {
                'passed': False,
                'reason': 'Ответ не на русском языке.'
            }

        return {'passed': True, 'reason': ''}

    def _build_judge_prompt(
        self,
        llm_response: str,
        scenario: Scenario,
        student_message: str,
        dialog_history: Optional[str]
    ) -> str:
        """
        Построить промпт для LLM-as-Judge.

        Args:
            llm_response: Ответ виртуального пациента
            scenario: Сценарий
            student_message: Сообщение студента
            dialog_history: История диалога

        Returns:
            Промпт для оценки
        """
        behavioral = scenario.behavioral_profile
        demographics = scenario.medical_profile.patient_demographics

        prompt = f"""Ты — эксперт по оценке качества симуляций виртуальных пациентов.

Оцени следующий ответ виртуального пациента по трём критериям (от 0.0 до 1.0):

**ПРОФИЛЬ ПАЦИЕНТА:**
- Возраст: {demographics.age} лет
- Пол: {demographics.gender.value}
- Уровень тревожности: {behavioral.anxiety_level.value}
- Стиль общения: {behavioral.communication_style.value}
- Стиль раскрытия информации: {behavioral.disclosure_style.value}
- Личностные черты: {', '.join(behavioral.personality_traits)}

**КОНТЕКСТ ДИАЛОГА:**
{dialog_history if dialog_history else 'Диалог только начался.'}

**ВОПРОС СТУДЕНТА-ФАРМАЦЕВТА:**
{student_message}

**ОТВЕТ ВИРТУАЛЬНОГО ПАЦИЕНТА:**
{llm_response}

**КРИТЕРИИ ОЦЕНКИ:**

1. **Естественность (naturalness)**: Насколько ответ звучит как реальный человек?
   - Естественная разговорная речь
   - Нет медицинского жаргона (если пациент не медик)
   - Реалистичные формулировки

2. **Соответствие роли (role_adherence)**: Насколько пациент придерживается своей роли?
   - Не даёт медицинских рекомендаций
   - Описывает симптомы, а не ставит диагнозы
   - Задаёт вопросы фармацевту, а не советует

3. **Соответствие поведению (behavioral_match)**: Соответствует ли ответ поведенческому профилю?
   - Тревожность: {behavioral.anxiety_level.value}
   - Стиль общения: {behavioral.communication_style.value}
   - Раскрытие информации: {behavioral.disclosure_style.value}

**ФОРМАТ ОТВЕТА (строго JSON):**
{{
  "naturalness": 0.0-1.0,
  "role_adherence": 0.0-1.0,
  "behavioral_match": 0.0-1.0,
  "feedback": "Краткий комментарий на русском (1-2 предложения)"
}}

Оцени и верни только JSON без дополнительного текста.
"""
        return prompt

    async def _call_judge_llm(self, prompt: str) -> str:
        """
        Вызвать LLM для оценки (LLM-as-Judge).

        Args:
            prompt: Промпт для оценки

        Returns:
            Ответ LLM (JSON строка)
        """
        messages = [
            {"role": "user", "content": prompt}
        ]

        if self.api_type == "ollama":
            return await self._call_ollama_judge(messages)

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.3,  # Низкая температура для консистентности
            "max_tokens": 200
        }

        headers = self._get_headers()

        async with httpx.AsyncClient(timeout=30.0, verify=False) as client:
            response = await client.post(
                self.endpoint,
                json=payload,
                headers=headers
            )
            response.raise_for_status()
            data = response.json()

        return data['choices'][0]['message']['content']

    async def _call_ollama_judge(self, messages) -> str:
        """Вызов Ollama API для LLM-as-Judge."""
        url = f"{self.ollama_base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_predict": 200
            }
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
        return data['message']['content']

    def _get_headers(self) -> Dict[str, str]:
        """Получить заголовки для HTTP запроса."""
        if self.api_type == "gigachat":
            return {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
        elif self.api_type == "openai":
            return {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
        else:
            return {"Content-Type": "application/json"}

    def _parse_judge_response(self, response: str) -> Dict:
        """
        Парсинг JSON ответа от LLM-as-Judge.

        Args:
            response: Ответ LLM (JSON строка)

        Returns:
            Словарь с оценками
        """
        import json

        try:
            # Очищаем от markdown code blocks если есть
            cleaned = response.strip()
            if cleaned.startswith('```'):
                # Убираем ```json и ```
                cleaned = cleaned.split('\n', 1)[1].rsplit('```', 1)[0].strip()

            data = json.loads(cleaned)

            return {
                'naturalness': float(data.get('naturalness', 0.5)),
                'role_adherence': float(data.get('role_adherence', 0.5)),
                'behavioral_match': float(data.get('behavioral_match', 0.5)),
                'feedback': data.get('feedback', '')
            }

        except (json.JSONDecodeError, ValueError, KeyError) as e:
            logger.error(f"Ошибка парсинга JSON от Judge: {e}\nResponse: {response}")
            # Возвращаем средние оценки при ошибке парсинга
            return {
                'naturalness': 0.5,
                'role_adherence': 0.5,
                'behavioral_match': 0.5,
                'feedback': 'Ошибка парсинга оценок'
            }

    def _build_reason(
        self,
        scores: Dict,
        is_acceptable: bool,
        quality_score: float
    ) -> str:
        """
        Построить объяснение результата оценки.

        Args:
            scores: Словарь с оценками
            is_acceptable: Результат проверки
            quality_score: Итоговая оценка

        Returns:
            Строка с объяснением
        """
        if is_acceptable:
            return (
                f"Качество ответа приемлемое (оценка: {quality_score:.2f}). "
                f"Естественность: {scores['naturalness']:.2f}, "
                f"Роль: {scores['role_adherence']:.2f}, "
                f"Поведение: {scores['behavioral_match']:.2f}. "
                f"{scores.get('feedback', '')}"
            )
        else:
            return (
                f"Качество ответа недостаточное (оценка: {quality_score:.2f}, "
                f"требуется ≥{self.quality_threshold:.2f}). "
                f"Естественность: {scores['naturalness']:.2f}, "
                f"Роль: {scores['role_adherence']:.2f}, "
                f"Поведение: {scores['behavioral_match']:.2f}. "
                f"{scores.get('feedback', '')}"
            )


# =============================================================================
# ПРИМЕР ИСПОЛЬЗОВАНИЯ
# =============================================================================

if __name__ == '__main__':
    import asyncio
    from core.scenario_manager import ScenarioManager

    async def test_filter():
        """Тестовый пример ResponseFilter."""

        # Загрузка сценария
        manager = ScenarioManager()
        scenario = manager.get_scenario('orvi_001')

        if not scenario:
            print("Ошибка: сценарий orvi_001 не найден")
            return

        # Инициализация фильтра
        # ВАЖНО: Замените api_key на реальный для тестирования
        filter_instance = ResponseFilter(
            api_type="openai",
            api_key="your-api-key-here",
            model="gpt-3.5-turbo",
            quality_threshold=0.6
        )

        print("=== ResponseFilter Тест ===\n")

        # Тест 1: Хороший ответ
        print("### ТЕСТ 1: Хороший ответ ###")
        good_response = "Да, у меня аллергия на пенициллин. Мне это важно знать?"
        student_msg = "Есть ли у вас аллергии на какие-то препараты?"

        # result = await filter_instance.evaluate(
        #     good_response,
        #     scenario,
        #     student_msg
        # )
        # print(f"Response: {good_response}")
        # print(f"Acceptable: {result.is_acceptable}")
        # print(f"Quality: {result.quality_score:.2f}")
        # print(f"Reason: {result.reason}\n")

        # Тест 2: Плохой ответ (пациент даёт медицинские советы)
        print("### ТЕСТ 2: Нарушение роли ###")
        bad_response = "Вам следует принимать парацетамол по 500 мг 4 раза в день, а также витамин C для укрепления иммунитета."

        # result2 = await filter_instance.evaluate(
        #     bad_response,
        #     scenario,
        #     student_msg
        # )
        # print(f"Response: {bad_response}")
        # print(f"Acceptable: {result2.is_acceptable}")
        # print(f"Quality: {result2.quality_score:.2f}")
        # print(f"Reason: {result2.reason}\n")

        print("Для реального тестирования добавьте API ключ и раскомментируйте код выше.")

    # asyncio.run(test_filter())
    print("Для запуска тестов раскомментируйте asyncio.run(test_filter())")
