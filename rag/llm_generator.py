"""
LLMGenerator адаптированный под PDF спецификацию.

Параметры генерации согласно PDF (раздел 5.3):
- temperature = 0.7
- top_p = 0.9
- max_tokens = 150
- frequency_penalty = 0.3

Интеграция с PromptBuilder и ContextBuilder.
"""

import logging
import time
from typing import List, Dict, Optional
import httpx
import os
import base64
import uuid
from pathlib import Path

from monitoring import metrics, alert_manager, ALERT_OLLAMA_DOWN, ALERT_LLM_ERRORS

from models.scenario import Scenario
from .prompt_builder import PromptBuilder
from .context_builder import ContextBuilder

logger = logging.getLogger(__name__)


class LLMGenerator:
    """
    Генератор реплик виртуального пациента согласно PDF спецификации.

    Функциональность:
    - Использует PromptBuilder для построения промптов
    - Использует ContextBuilder для форматирования контекста
    - Параметры LLM настроены согласно PDF
    - Поддержка GigaChat, OpenAI, совместимых API
    """

    def __init__(
        self,
        api_type: str = "gigachat",
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        model: str = "GigaChat",
        # PDF параметры (раздел 5.3)
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 150,
        frequency_penalty: float = 0.3,
        # Ollama
        ollama_base_url: str = "http://localhost:11434",
        # Builders
        prompt_builder: Optional[PromptBuilder] = None,
        context_builder: Optional[ContextBuilder] = None
    ):
        """
        Инициализация генератора.

        Args:
            api_type: Тип API ('gigachat', 'openai', 'ollama')
            api_key: API ключ
            endpoint: URL эндпоинта API
            model: Название модели
            temperature: Температура генерации (PDF: 0.7)
            top_p: Nucleus sampling (PDF: 0.9)
            max_tokens: Максимальная длина ответа (PDF: 150)
            frequency_penalty: Штраф за частоту (PDF: 0.3)
            ollama_base_url: URL Ollama сервера (по умолчанию http://localhost:11434)
            prompt_builder: PromptBuilder инстанс (если None — создастся автоматически)
            context_builder: ContextBuilder инстанс (если None — создастся автоматически)
        """
        self.api_type = api_type
        self.api_key = api_key
        self.model = model

        # PDF параметры
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.frequency_penalty = frequency_penalty

        # Builders
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.context_builder = context_builder or ContextBuilder(max_tokens=6000)

        # Установка эндпоинтов
        if api_type == "ollama":
            self.ollama_base_url = ollama_base_url
            self.endpoint = None  # Ollama использует свой формат URL
            logger.info(f"Ollama клиент: {ollama_base_url}, model={model}")
        elif endpoint is None:
            if api_type == "gigachat":
                self.endpoint = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"
            elif api_type == "openai":
                self.endpoint = "https://api.openai.com/v1/chat/completions"
            else:
                raise ValueError(f"Неизвестный тип API: {api_type}")
        else:
            self.endpoint = endpoint

        # Для GigaChat получаем client_id и scope
        if api_type == "gigachat":
            self.client_id = os.getenv("GIGACHAT_CLIENT_ID")
            self.client_secret = api_key  # api_key это client_secret для GigaChat
            self.scope = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
            self.oauth_token = None
            self.oauth_token_ts = 0.0  # timestamp получения токена
            self._gigachat_token_ttl = 25 * 60  # обновлять за 5 минут до истечения (TTL=30m)

        logger.info(
            f"LLMGenerator инициализирован: {api_type}, model={model}, "
            f"temp={temperature}, top_p={top_p}, max_tokens={max_tokens}"
        )

    async def generate_patient_response(
        self,
        scenario: Scenario,
        student_message: str,
        retrieved_drugs: List[Dict],
        dialog_history: List[Dict[str, str]],
        budget_rub: Optional[int] = None,
    ) -> Dict:
        """
        Генерировать реплику виртуального пациента.

        Args:
            scenario: Объект сценария
            student_message: Сообщение студента-фармацевта
            retrieved_drugs: Топ-5 препаратов из hybrid retrieval
            dialog_history: История диалога [{role: 'student'|'patient', text: '...'}]

        Returns:
            Словарь с ответом и метаданными:
            {
                'response': str,              # Ответ пациента
                'retrieved_count': int,        # Количество использованных препаратов
                'model': str,                  # Название модели
                'finish_reason': str,          # Причина завершения генерации
                'tokens_used': int             # Использовано токенов (если доступно)
            }
        """
        # Построение истории диалога
        dialog_context = self.context_builder.build_dialog_history(
            dialog_history,
            max_messages=15
        )

        # Построение промптов (drugs_context не передаётся пациенту — он не должен знать препараты заранее)
        system_prompt = self.prompt_builder.build_system_prompt(
            scenario=scenario,
            dialog_history=dialog_context,
            student_message=student_message,
            budget_rub=budget_rub,
        )

        user_prompt = self.prompt_builder.build_user_prompt(
            scenario=scenario,
            dialog_history=dialog_context,
            student_message=student_message
        )

        # Формирование запроса к LLM API
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        # Диспетчеризация по типу API
        if self.api_type == "ollama":
            result = await self._call_ollama(messages)
        else:
            result = await self._call_api(messages)

        # Проверка принципов: если нарушение — одна перегенерация
        patient_text = result['content'].strip()
        if not self._check_principles(patient_text, scenario):
            logger.warning("Нарушение принципов в ответе пациента, перегенерация...")
            retry_content = await self._retry_with_reminder(messages)
            if retry_content:
                result['content'] = retry_content

        return {
            'response': result['content'].strip(),
            'retrieved_count': len(retrieved_drugs),
            'model': self.model,
            'finish_reason': result.get('finish_reason', 'unknown'),
            'tokens_used': result.get('tokens_used', 0)
        }

    async def _call_ollama(self, messages: List[Dict]) -> Dict:
        """
        Вызов Ollama API.

        Args:
            messages: Список сообщений [{role, content}]

        Returns:
            Словарь с content, finish_reason, tokens_used
        """
        url = f"{self.ollama_base_url}/api/chat"

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "num_predict": self.max_tokens,
                "num_ctx": 8192
            }
        }

        _t0 = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=300.0) as client:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()

            metrics.record_llm_call(time.monotonic() - _t0, success=True)
            return {
                'content': data['message']['content'],
                'finish_reason': 'stop',
                'tokens_used': data.get('prompt_eval_count', 0) + data.get('eval_count', 0)
            }

        except httpx.HTTPStatusError as e:
            metrics.record_llm_call(
                time.monotonic() - _t0, False, f"http_{e.response.status_code}"
            )
            logger.error(f"Ollama HTTP ошибка: {e.response.status_code} - {e.response.text}")
            raise
        except httpx.ConnectError:
            metrics.record_llm_call(time.monotonic() - _t0, False, "connect_error")
            import asyncio as _asyncio
            _asyncio.create_task(
                alert_manager.send_alert(
                    ALERT_OLLAMA_DOWN,
                    f"Ollama недоступен: {self.ollama_base_url}"
                )
            )
            logger.error(f"Не удалось подключиться к Ollama по адресу {self.ollama_base_url}. Убедитесь, что Ollama запущен.")
            raise
        except Exception as e:
            metrics.record_llm_call(time.monotonic() - _t0, False, type(e).__name__)
            logger.error(f"Ошибка Ollama ({type(e).__name__}): {e}")
            raise

    async def _call_api(self, messages: List[Dict], _retried: bool = False) -> Dict:
        """
        Вызов GigaChat/OpenAI API.

        Args:
            messages: Список сообщений [{role, content}]
            _retried: Внутренний флаг (True если уже была одна повторная попытка с новым токеном)

        Returns:
            Словарь с content, finish_reason, tokens_used
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "frequency_penalty": self.frequency_penalty
        }

        headers = await self._get_headers()

        _t0 = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=30.0, verify=False) as client:
                response = await client.post(
                    self.endpoint,
                    json=payload,
                    headers=headers
                )
                response.raise_for_status()
                data = response.json()

            metrics.record_llm_call(time.monotonic() - _t0, success=True)
            choice = data['choices'][0]
            return {
                'content': choice['message']['content'],
                'finish_reason': choice.get('finish_reason', 'unknown'),
                'tokens_used': data.get('usage', {}).get('total_tokens', 0)
            }

        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            # GigaChat: токен мог истечь — сбросить и повторить один раз
            if self.api_type == "gigachat" and status in (400, 401) and not _retried:
                logger.warning("GigaChat %d — сбрасываю OAuth токен и повторяю запрос", status)
                self.oauth_token = None
                self.oauth_token_ts = 0.0
                return await self._call_api(messages, _retried=True)

            metrics.record_llm_call(
                time.monotonic() - _t0, False, f"http_{status}"
            )
            import asyncio as _asyncio
            _asyncio.create_task(
                alert_manager.send_alert(
                    ALERT_LLM_ERRORS,
                    f"LLM API ошибка {status}: {self.api_type}"
                )
            )
            logger.error(
                f"HTTP ошибка при генерации: {status} - {e.response.text}"
            )
            raise
        except Exception as e:
            metrics.record_llm_call(time.monotonic() - _t0, False, type(e).__name__)
            logger.error(f"Ошибка при генерации: {e}")
            raise

    async def _get_gigachat_token(self) -> str:
        """Получить OAuth токен для GigaChat."""
        token_url = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
        credentials = f"{self.client_id}:{self.client_secret}".encode("utf-8")
        encoded = base64.b64encode(credentials).decode("ascii")

        headers = {
            "Authorization": f"Basic {encoded}",
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
            "RqUID": str(uuid.uuid4())
        }
        data = {"scope": self.scope}

        async with httpx.AsyncClient(timeout=30.0, verify=False) as client:
            response = await client.post(token_url, headers=headers, data=data)
            response.raise_for_status()
            payload = response.json()
            return payload.get("access_token")

    async def _get_headers(self) -> Dict[str, str]:
        """
        Получить заголовки для HTTP запроса.

        Returns:
            Словарь заголовков
        """
        if self.api_type == "gigachat":
            token_expired = (
                not self.oauth_token
                or (time.monotonic() - self.oauth_token_ts) > self._gigachat_token_ttl
            )
            if token_expired:
                logger.info("GigaChat OAuth: получаю новый токен")
                self.oauth_token = await self._get_gigachat_token()
                self.oauth_token_ts = time.monotonic()

            return {
                "Authorization": f"Bearer {self.oauth_token}",
                "Content-Type": "application/json",
                "Accept": "application/json"
            }
        elif self.api_type == "openai":
            return {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
        else:
            return {"Content-Type": "application/json"}

    async def generate_baseline(
        self,
        scenario: Scenario,
        student_message: str,
        dialog_history: List[Dict[str, str]]
    ) -> Dict:
        """
        Генерация БЕЗ RAG контекста (baseline для сравнения).

        Используется для экспериментов по оценке эффективности RAG.

        Args:
            scenario: Объект сценария
            student_message: Сообщение студента
            dialog_history: История диалога

        Returns:
            Ответ без контекста препаратов из БД
        """
        dialog_context = self.context_builder.build_dialog_history(
            dialog_history,
            max_messages=15
        )

        system_prompt = self.prompt_builder.build_system_prompt(
            scenario=scenario,
            dialog_history=dialog_context,
            student_message=student_message
        )

        user_prompt = self.prompt_builder.build_user_prompt(
            scenario=scenario,
            dialog_history=dialog_context,
            student_message=student_message
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        # Диспетчеризация по типу API
        if self.api_type == "ollama":
            result = await self._call_ollama(messages)
        else:
            result = await self._call_api(messages)

        return {
            'response': result['content'].strip(),
            'retrieved_count': 0,
            'model': self.model,
            'finish_reason': result.get('finish_reason', 'unknown'),
            'tokens_used': result.get('tokens_used', 0),
            'baseline': True
        }

    def _check_principles(self, text: str, scenario) -> bool:
        """
        Быстрая regex-проверка принципов ответа пациента.

        Возвращает True если ответ корректен, False при нарушении.
        """
        import re

        text_lower = text.lower()

        # Проверка 1: ответ только на русском (нет английских слов >3 букв и нет CJK)
        english_words = re.findall(r'\b[a-zA-Z]{4,}\b', text)
        if english_words:
            logger.debug("Нарушение принципов: английский текст: %s", english_words)
            return False
        cjk_chars = re.findall(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]', text)
        if cjk_chars:
            logger.debug("Нарушение принципов: CJK символы в ответе (%d символов)", len(cjk_chars))
            return False

        # Проверка 2: пациент не называет диагноз явно
        diagnosis_words = [
            w for w in re.split(r'\W+', scenario.medical_profile.diagnosis.lower())
            if len(w) > 4
        ]
        matches = sum(1 for w in diagnosis_words if w in text_lower)
        if len(diagnosis_words) > 0 and matches >= 2:
            logger.debug("Нарушение принципов: назван диагноз в ответе пациента")
            return False

        # Проверка 3: нет нарушений роли (третье лицо, метатекст)
        role_break_patterns = [
            r'фармацевт\s+сказал',
            r'студент\s+предложил',
            r'^\s*пациент\s*:',
        ]
        for pattern in role_break_patterns:
            if re.search(pattern, text_lower):
                logger.debug("Нарушение принципов: нарушение роли (паттерн: %s)", pattern)
                return False

        return True

    async def _retry_with_reminder(self, messages: List[Dict]) -> Optional[str]:
        """
        Перегенерация с напоминанием о принципах.

        Добавляет суффикс к user-сообщению и вызывает LLM один раз.
        """
        reminder = (
            "\n\nКРИТИЧЕСКИ ВАЖНО: отвечай ИСКЛЮЧИТЕЛЬНО на русском языке. "
            "НИКАКОГО китайского, английского или любого другого языка. "
            "Пиши только по-русски, от первого лица, как пациент в аптеке."
        )
        messages_retry = [
            messages[0],
            {"role": messages[1]["role"], "content": messages[1]["content"] + reminder},
        ]
        try:
            if self.api_type == "ollama":
                result = await self._call_ollama(messages_retry)
            else:
                result = await self._call_api(messages_retry)
            return result['content'].strip()
        except Exception as e:
            logger.warning("Перегенерация не удалась: %s", e)
            return None


# =============================================================================
# ПРИМЕР ИСПОЛЬЗОВАНИЯ
# =============================================================================

if __name__ == '__main__':
    import asyncio

    async def test_generator():
        """Тестовый пример использования LLMGenerator."""

        # Загрузка сценария
        from core.scenario_manager import ScenarioManager

        manager = ScenarioManager()
        scenario = manager.get_scenario('orvi_001')

        if not scenario:
            print("Ошибка: сценарий orvi_001 не найден")
            return

        # Инициализация генератора
        # ВАЖНО: Замените api_key на реальный для тестирования
        generator = LLMGenerator(
            api_type="openai",  # Или "gigachat"
            api_key="your-api-key-here",
            model="gpt-3.5-turbo"
        )

        # Тестовые препараты (из hybrid retrieval)
        test_drugs = [
            {
                'id': 1,
                'name': 'Парацетамол таблетки 500 мг',
                'active_substance': 'Парацетамол',
                'description': 'Жаропонижающее и обезболивающее средство.',
                'indications': 'Лихорадочный синдром, головная боль, миалгия.',
                'contraindications': 'Тяжелые нарушения функции печени.',
                'dosage': 'По 500 мг до 4 раз в день.',
                'prescription_required': False
            },
            {
                'id': 2,
                'name': 'Ринза порошок',
                'active_substance': 'Парацетамол + Фенилэфрин',
                'description': 'Комбинированный препарат для лечения ОРВИ.',
                'indications': 'ОРВИ, грипп.',
                'contraindications': 'Беременность, гипертония.',
                'prescription_required': False
            }
        ]

        # Тестовая история диалога
        test_dialog = [
            {'role': 'student', 'text': 'Здравствуйте! Чем могу помочь?'},
            {'role': 'patient', 'text': 'Здравствуйте, у меня температура 38.5 и насморк.'},
            {'role': 'student', 'text': 'Как давно у вас эти симптомы?'},
            {'role': 'patient', 'text': 'С вчерашнего вечера.'}
        ]

        student_message = "Есть ли у вас аллергии на какие-то препараты?"

        print("=== Тест LLMGenerator ===\n")
        print(f"Сценарий: {scenario.title}")
        print(f"Студент спрашивает: {student_message}\n")

        print("Генерация ответа...\n")

        # Генерация ответа (раскомментируйте при наличии API ключа)
        # result = await generator.generate_patient_response(
        #     scenario=scenario,
        #     student_message=student_message,
        #     retrieved_drugs=test_drugs,
        #     dialog_history=test_dialog
        # )
        #
        # print(f"Ответ пациента: {result['response']}")
        # print(f"Использовано препаратов: {result['retrieved_count']}")
        # print(f"Модель: {result['model']}")
        # print(f"Токенов: {result['tokens_used']}")

        print("Для реального тестирования добавьте API ключ и раскомментируйте код выше.")

    # asyncio.run(test_generator())
    print("Для запуска тестов раскомментируйте asyncio.run(test_generator())")
