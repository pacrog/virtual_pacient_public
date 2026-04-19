"""
LLM Generator для RAG pipeline.

Генерирует ответы виртуального пациента с использованием контекста
из retrieval препаратов.
"""

import logging
from typing import List, Dict, Optional
import httpx

logger = logging.getLogger(__name__)


class LLMGenerator:
    """
    Генератор ответов на базе LLM с RAG-контекстом.

    Поддерживает:
    - GigaChat API
    - OpenAI-совместимые API
    """

    def __init__(
        self,
        api_type: str = "gigachat",
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        model: str = "GigaChat",
        temperature: float = 0.7,
        max_tokens: int = 500
    ):
        """
        Инициализация генератора.

        Args:
            api_type: Тип API ('gigachat', 'openai')
            api_key: API ключ
            endpoint: URL эндпоинта API
            model: Название модели
            temperature: Температура генерации (0.0 - 1.0)
            max_tokens: Максимальная длина ответа
        """
        self.api_type = api_type
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Установка эндпоинтов по умолчанию
        if endpoint is None:
            if api_type == "gigachat":
                self.endpoint = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"
            elif api_type == "openai":
                self.endpoint = "https://api.openai.com/v1/chat/completions"
            else:
                raise ValueError(f"Неизвестный тип API: {api_type}")
        else:
            self.endpoint = endpoint

        logger.info(f"LLMGenerator инициализирован: {api_type}, model={model}")

    def _format_drug_context(self, drugs_info: List[Dict]) -> str:
        """
        Форматировать информацию о препаратах для промпта.

        Args:
            drugs_info: Список словарей с информацией о препаратах

        Returns:
            Отформатированный текст с информацией о препаратах
        """
        if not drugs_info:
            return "Информация о препаратах не найдена в базе данных."

        context_parts = []
        for i, drug in enumerate(drugs_info, 1):
            parts = [f"Препарат {i}: {drug.get('name', 'Неизвестно')}"]

            if drug.get('description'):
                parts.append(f"Описание: {drug['description'][:300]}...")

            if drug.get('active_substances'):
                substances = drug['active_substances']
                if isinstance(substances, list):
                    substances_str = ', '.join(substances[:3])
                else:
                    substances_str = substances
                parts.append(f"Действующие вещества: {substances_str}")

            if drug.get('indications'):
                indications = drug['indications']
                if isinstance(indications, list):
                    indications_str = ', '.join(indications[:5])
                else:
                    indications_str = indications
                parts.append(f"Показания: {indications_str}")

            if drug.get('prescription_status'):
                parts.append(f"Рецептурность: {drug['prescription_status']}")

            context_parts.append('\n'.join(parts))

        return '\n\n'.join(context_parts)

    def _build_system_prompt(self) -> str:
        """
        Создать системный промпт для виртуального пациента.

        Returns:
            Системный промпт
        """
        return """Вы — виртуальный пациент в аптеке для обучения фармацевтов.

Ваша роль:
- Вы пришли в аптеку с определенными симптомами
- Отвечайте на вопросы фармацевта естественно и правдоподобно
- Предоставляйте дополнительную информацию о симптомах, если фармацевт спрашивает
- НЕ рекомендуйте препараты самостоятельно — это работа фармацевта
- Будьте реалистичным пациентом: иногда не знаете точных медицинских терминов

Важные правила:
1. Используйте ТОЛЬКО информацию из предоставленного контекста о препаратах
2. Если информации недостаточно, скажите "Я не знаю" вместо выдумывания
3. Не упоминайте конкретные препараты, если фармацевт не спросил напрямую
4. Отвечайте кратко и по существу (2-3 предложения)
"""

    def _build_user_prompt(
        self,
        patient_query: str,
        retrieved_drugs: List[Dict],
        conversation_history: Optional[List[Dict]] = None
    ) -> str:
        """
        Создать пользовательский промпт с контекстом.

        Args:
            patient_query: Запрос/вопрос от фармацевта
            retrieved_drugs: Релевантные препараты из retrieval
            conversation_history: История диалога

        Returns:
            Промпт с контекстом
        """
        # Контекст о препаратах
        drug_context = self._format_drug_context(retrieved_drugs)

        # История диалога
        history_text = ""
        if conversation_history:
            history_parts = []
            for msg in conversation_history[-5:]:  # Последние 5 сообщений
                role = "Фармацевт" if msg['role'] == 'pharmacist' else "Пациент"
                history_parts.append(f"{role}: {msg['content']}")
            history_text = "\n".join(history_parts)

        prompt_parts = []

        if history_text:
            prompt_parts.append(f"История диалога:\n{history_text}\n")

        prompt_parts.append(f"Информация о препаратах из базы данных:\n{drug_context}\n")

        prompt_parts.append(f"Вопрос фармацевта: {patient_query}\n")

        prompt_parts.append("Ваш ответ как пациента (2-3 предложения):")

        return "\n".join(prompt_parts)

    async def generate(
        self,
        patient_query: str,
        retrieved_drugs: List[Dict],
        conversation_history: Optional[List[Dict]] = None
    ) -> Dict:
        """
        Генерировать ответ виртуального пациента.

        Args:
            patient_query: Запрос/вопрос от фармацевта
            retrieved_drugs: Релевантные препараты из retrieval
            conversation_history: История диалога

        Returns:
            Словарь с ответом и метаданными:
            {
                'response': str,
                'retrieved_count': int,
                'model': str,
                'finish_reason': str
            }
        """
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(
            patient_query,
            retrieved_drugs,
            conversation_history
        )

        # Формирование запроса к API
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }

        headers = self._get_headers()

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    self.endpoint,
                    json=payload,
                    headers=headers
                )
                response.raise_for_status()
                data = response.json()

            # Извлечение ответа
            if self.api_type == "gigachat":
                generated_text = data['choices'][0]['message']['content']
                finish_reason = data['choices'][0].get('finish_reason', 'unknown')
            else:  # OpenAI-compatible
                generated_text = data['choices'][0]['message']['content']
                finish_reason = data['choices'][0].get('finish_reason', 'unknown')

            return {
                'response': generated_text.strip(),
                'retrieved_count': len(retrieved_drugs),
                'model': self.model,
                'finish_reason': finish_reason
            }

        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP ошибка при генерации: {e.response.status_code} - {e.response.text}")
            raise
        except Exception as e:
            logger.error(f"Ошибка при генерации: {e}")
            raise

    def _get_headers(self) -> Dict[str, str]:
        """
        Получить заголовки для HTTP запроса.

        Returns:
            Словарь заголовков
        """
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

    async def generate_baseline(
        self,
        patient_query: str,
        conversation_history: Optional[List[Dict]] = None
    ) -> Dict:
        """
        Генерация без RAG (baseline для сравнения).

        Args:
            patient_query: Запрос фармацевта
            conversation_history: История диалога

        Returns:
            Ответ без контекста из БД
        """
        system_prompt = self._build_system_prompt()

        # Упрощенный промпт без информации о препаратах
        history_text = ""
        if conversation_history:
            history_parts = []
            for msg in conversation_history[-5:]:
                role = "Фармацевт" if msg['role'] == 'pharmacist' else "Пациент"
                history_parts.append(f"{role}: {msg['content']}")
            history_text = "\n".join(history_parts)

        user_prompt_parts = []
        if history_text:
            user_prompt_parts.append(f"История диалога:\n{history_text}\n")
        user_prompt_parts.append(f"Вопрос фармацевта: {patient_query}\n")
        user_prompt_parts.append("Ваш ответ как пациента (2-3 предложения):")

        user_prompt = "\n".join(user_prompt_parts)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }

        headers = self._get_headers()

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    self.endpoint,
                    json=payload,
                    headers=headers
                )
                response.raise_for_status()
                data = response.json()

            generated_text = data['choices'][0]['message']['content']
            finish_reason = data['choices'][0].get('finish_reason', 'unknown')

            return {
                'response': generated_text.strip(),
                'retrieved_count': 0,
                'model': self.model,
                'finish_reason': finish_reason,
                'baseline': True
            }

        except Exception as e:
            logger.error(f"Ошибка при baseline генерации: {e}")
            raise


if __name__ == '__main__':
    import asyncio

    async def test_generator():
        # Тестовые данные
        generator = LLMGenerator(
            api_type="openai",  # Замените на "gigachat" при наличии ключа
            api_key="your-api-key-here",
            model="gpt-3.5-turbo"
        )

        retrieved_drugs = [
            {
                'name': 'Парацетамол',
                'description': 'Жаропонижающее и обезболивающее средство',
                'active_substances': ['Парацетамол'],
                'indications': ['лихорадка', 'головная боль', 'боль'],
                'prescription_status': 'Без рецепта'
            },
            {
                'name': 'Ибупрофен',
                'description': 'НПВС с жаропонижающим и противовоспалительным действием',
                'active_substances': ['Ибупрофен'],
                'indications': ['лихорадка', 'воспаление', 'боль'],
                'prescription_status': 'Без рецепта'
            }
        ]

        query = "У меня высокая температура 38.5 и болит голова. Что посоветуете?"

        print("Генерация ответа...")
        result = await generator.generate(query, retrieved_drugs)

        print(f"\nОтвет: {result['response']}")
        print(f"Использовано препаратов: {result['retrieved_count']}")
        print(f"Модель: {result['model']}")

    # asyncio.run(test_generator())
    print("Для тестирования раскомментируйте последнюю строку и добавьте API ключ")
