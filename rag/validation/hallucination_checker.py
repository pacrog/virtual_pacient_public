"""
HallucinationChecker - проверка фактической корректности ответа LLM.

Согласно PDF спецификации (раздел 6.1):
- Проверяет, что LLM не упоминает препараты, которых нет в контексте
- Извлекает названия препаратов из ответа
- Сравнивает с препаратами из retrieval контекста
- Блокирует ответы с галлюцинациями
"""

import re
import logging
from typing import List, Dict, Set, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class HallucinationCheckResult:
    """Результат проверки на галлюцинации."""
    is_valid: bool
    hallucinated_drugs: List[str]
    mentioned_drugs: List[str]
    confidence: float
    reason: str


class HallucinationChecker:
    """
    Проверка ответа LLM на галлюцинации о препаратах.

    Функциональность:
    - Извлечение названий препаратов из текста ответа
    - Сравнение с препаратами из RAG контекста
    - Определение галлюцинированных препаратов
    - Вынесение вердикта: valid/invalid
    """

    def __init__(
        self,
        strict_mode: bool = True,
        allow_generic_names: bool = True,
        hallucination_threshold: float = 0.0
    ):
        """
        Инициализация HallucinationChecker.

        Args:
            strict_mode: Строгий режим (блокировать при любой галлюцинации)
            allow_generic_names: Разрешить упоминание МНН (международные названия)
            hallucination_threshold: Порог допустимых галлюцинаций (0.0-1.0)
                                    0.0 = ни одной галлюцинации (строго)
                                    0.3 = до 30% галлюцинаций допустимо
                                    1.0 = все галлюцинации допустимы (отключено)
        """
        self.strict_mode = strict_mode
        self.allow_generic_names = allow_generic_names
        self.hallucination_threshold = hallucination_threshold

        # Регулярные выражения для извлечения названий препаратов
        # Паттерны: с заглавной буквы, возможно в кавычках
        self.drug_patterns = [
            r'[«"]([А-ЯЁ][а-яё\-]+(?:\s+[А-ЯЁ][а-яё\-]+)?)[»"]',  # В кавычках
            r'\b([А-ЯЁ][а-яё\-]+(?:\s+[А-ЯЁ][а-яё\-]+)?)\b',      # Без кавычек
        ]

        # Расширенный список стоп-слов (не являются названиями препаратов)
        self.stop_words = {
            # Приветствия и вежливость
            'Здравствуйте', 'Спасибо', 'Пожалуйста', 'Хорошо', 'Извините',
            'Простите', 'Добрый', 'Доброе', 'Добрая',
            # Вопросительные слова
            'Подскажите', 'Скажите', 'Расскажите', 'Объясните', 'Помогите',
            'Какой', 'Какая', 'Какое', 'Который', 'Которая', 'Которые',
            'Что', 'Где', 'Когда', 'Почему', 'Как', 'Куда', 'Откуда',
            # Глаголы и вспомогательные слова
            'Есть', 'Был', 'Была', 'Было', 'Были', 'Будет', 'Буду', 'Будем',
            'Могу', 'Можно', 'Можете', 'Нельзя', 'Нужно', 'Надо',
            'Хочу', 'Хочется', 'Хотите', 'Принимаю', 'Принимать',
            # Указательные и союзы
            'Да', 'Нет', 'Если', 'Тогда', 'Потом', 'Теперь', 'Сейчас',
            'Например', 'Также', 'Ещё', 'Уже', 'Только', 'Всё', 'Все',
            # Медицинские термины (не препараты)
            'Температура', 'Симптомы', 'Болит', 'Боль', 'Аллергия',
            'Беременность', 'Кормление', 'Ребёнок', 'Дети', 'Взрослый',
            # Частые ошибки парсинга
            'Понятно', 'Ясно', 'Конечно', 'Разумеется', 'Естественно'
        }

        logger.info(
            f"HallucinationChecker инициализирован: strict={strict_mode}, "
            f"allow_generic={allow_generic_names}, threshold={hallucination_threshold}"
        )

    def check(
        self,
        llm_response: str,
        retrieved_drugs: List[Dict]
    ) -> HallucinationCheckResult:
        """
        Проверить ответ LLM на галлюцинации о препаратах.

        Args:
            llm_response: Текст ответа от LLM
            retrieved_drugs: Список препаратов из RAG контекста

        Returns:
            HallucinationCheckResult с результатами проверки
        """
        # Извлекаем названия препаратов из ответа
        mentioned_drugs = self._extract_drug_names(llm_response)

        # Получаем список допустимых названий из контекста
        allowed_drugs = self._get_allowed_drug_names(retrieved_drugs)

        # Проверяем на галлюцинации
        hallucinated = self._find_hallucinations(mentioned_drugs, allowed_drugs)

        # Вынесение вердикта с учетом порога
        if not mentioned_drugs:
            # Если препараты не упоминались - всегда валидно
            is_valid = True
        elif self.strict_mode and self.hallucination_threshold == 0.0:
            # Строгий режим - ни одной галлюцинации
            is_valid = len(hallucinated) == 0
        else:
            # Гибкий режим - проверяем порог
            hallucination_rate = len(hallucinated) / len(mentioned_drugs) if mentioned_drugs else 0.0
            is_valid = hallucination_rate <= self.hallucination_threshold

        confidence = self._calculate_confidence(
            mentioned_drugs,
            allowed_drugs,
            hallucinated
        )

        reason = self._build_reason(
            mentioned_drugs,
            hallucinated,
            is_valid
        )

        logger.info(
            f"Hallucination check: valid={is_valid}, "
            f"mentioned={len(mentioned_drugs)}, hallucinated={len(hallucinated)}"
        )

        return HallucinationCheckResult(
            is_valid=is_valid,
            hallucinated_drugs=hallucinated,
            mentioned_drugs=mentioned_drugs,
            confidence=confidence,
            reason=reason
        )

    def _extract_drug_names(self, text: str) -> List[str]:
        """
        Извлечь названия препаратов из текста.

        Args:
            text: Текст ответа LLM

        Returns:
            Список найденных названий препаратов
        """
        found_drugs = set()

        # Контекстные маркеры препаратов
        drug_markers = [
            'таблетки', 'капсулы', 'сироп', 'суспензия', 'раствор',
            'порошок', 'капли', 'мазь', 'гель', 'спрей', 'пластырь',
            'препарат', 'лекарство', 'средство', 'принимать', 'пить'
        ]

        for pattern in self.drug_patterns:
            for match in re.finditer(pattern, text):
                drug_name = match.group(1).strip()

                # Фильтруем стоп-слова (case-insensitive)
                if drug_name in self.stop_words:
                    continue

                # Проверка длины (минимум 4 символа)
                if len(drug_name) < 4:
                    continue

                # Проверка что начинается с заглавной
                if not drug_name[0].isupper():
                    continue

                # Проверка что не в начале предложения (частая ошибка)
                start_pos = match.start()
                if start_pos == 0 or (start_pos > 0 and text[start_pos - 1] in '.!?'):
                    # Слово в начале предложения - скорее всего не препарат
                    # Проверяем контекст: есть ли рядом маркеры препарата
                    context_window = text[max(0, start_pos - 20):min(len(text), start_pos + len(drug_name) + 20)]
                    has_marker = any(marker in context_window.lower() for marker in drug_markers)
                    if not has_marker:
                        continue

                found_drugs.add(drug_name)

        return sorted(list(found_drugs))

    def _get_allowed_drug_names(self, retrieved_drugs: List[Dict]) -> Set[str]:
        """
        Получить список допустимых названий препаратов из контекста.

        Args:
            retrieved_drugs: Список препаратов из RAG

        Returns:
            Множество допустимых названий (торговые + МНН если разрешено)
        """
        allowed = set()

        for drug in retrieved_drugs:
            # Торговое название (обязательно)
            name = drug.get('name', '')
            if name:
                # Убираем форму выпуска (таблетки, сироп и т.д.)
                clean_name = self._clean_drug_name(name)
                allowed.add(clean_name)

            # МНН (международное непатентованное название)
            if self.allow_generic_names:
                active_substance = drug.get('active_substance', '')
                if active_substance:
                    # МНН может быть составным (например, "Парацетамол + Фенилэфрин")
                    for substance in active_substance.split('+'):
                        clean_substance = substance.strip()
                        if clean_substance:
                            allowed.add(clean_substance)

        return allowed

    def _clean_drug_name(self, name: str) -> str:
        """
        Очистить название препарата от формы выпуска и дозировки.

        Args:
            name: Полное название (например, "Парацетамол таблетки 500 мг")

        Returns:
            Очищенное название (например, "Парацетамол")
        """
        # Убираем формы выпуска
        forms = [
            'таблетки', 'капсулы', 'сироп', 'суспензия', 'раствор',
            'порошок', 'капли', 'мазь', 'гель', 'спрей', 'пластырь'
        ]

        name_lower = name.lower()
        for form in forms:
            if form in name_lower:
                # Берём часть до формы выпуска
                idx = name_lower.index(form)
                name = name[:idx].strip()
                break

        # Убираем дозировку (числа + мг/г/мл)
        name = re.sub(r'\d+\s*(мг|г|мл|%)', '', name).strip()

        return name

    def _find_hallucinations(
        self,
        mentioned: List[str],
        allowed: Set[str]
    ) -> List[str]:
        """
        Найти галлюцинированные препараты.

        Args:
            mentioned: Препараты, упомянутые в ответе
            allowed: Допустимые препараты из контекста

        Returns:
            Список галлюцинированных препаратов
        """
        hallucinated = []

        for drug in mentioned:
            # Проверяем точное совпадение
            if drug not in allowed:
                # Проверяем частичное совпадение (например, "Ринза" vs "Ринза порошок")
                partial_match = any(
                    drug.lower() in allowed_drug.lower() or
                    allowed_drug.lower() in drug.lower()
                    for allowed_drug in allowed
                )

                if not partial_match:
                    hallucinated.append(drug)

        return hallucinated

    def _calculate_confidence(
        self,
        mentioned: List[str],
        allowed: Set[str],
        hallucinated: List[str]
    ) -> float:
        """
        Рассчитать уверенность в корректности ответа.

        Args:
            mentioned: Упомянутые препараты
            allowed: Допустимые препараты
            hallucinated: Галлюцинированные препараты

        Returns:
            Уверенность от 0.0 до 1.0
        """
        if not mentioned:
            # Если препараты не упоминались — максимальная уверенность
            return 1.0

        # Процент корректных упоминаний
        correct_count = len(mentioned) - len(hallucinated)
        confidence = correct_count / len(mentioned)

        return confidence

    def _build_reason(
        self,
        mentioned: List[str],
        hallucinated: List[str],
        is_valid: bool
    ) -> str:
        """
        Построить объяснение результата проверки.

        Args:
            mentioned: Упомянутые препараты
            hallucinated: Галлюцинированные препараты
            is_valid: Результат валидации

        Returns:
            Строка с объяснением
        """
        if is_valid:
            if not mentioned:
                return "Препараты не упоминались в ответе."
            else:
                return f"Все упомянутые препараты ({', '.join(mentioned)}) присутствуют в контексте."
        else:
            return (
                f"Обнаружены галлюцинации: упомянуты препараты, которых нет в контексте - "
                f"{', '.join(hallucinated)}. "
                f"Допустимые препараты: должны быть только из предоставленного списка."
            )


# =============================================================================
# ПРИМЕР ИСПОЛЬЗОВАНИЯ
# =============================================================================

if __name__ == '__main__':
    # Инициализация
    checker = HallucinationChecker(strict_mode=True)

    print("=== HallucinationChecker Тест ===\n")

    # Тестовые данные
    retrieved_drugs = [
        {
            'name': 'Парацетамол таблетки 500 мг',
            'active_substance': 'Парацетамол'
        },
        {
            'name': 'Ринза порошок',
            'active_substance': 'Парацетамол + Фенилэфрин'
        },
        {
            'name': 'Ибупрофен таблетки 400 мг',
            'active_substance': 'Ибупрофен'
        }
    ]

    # Тест 1: Корректный ответ (упоминает препараты из контекста)
    print("### ТЕСТ 1: Корректный ответ ###")
    response_1 = "У меня аллергия на пенициллин. Можно ли мне принимать Парацетамол?"
    result_1 = checker.check(response_1, retrieved_drugs)
    print(f"Response: {response_1}")
    print(f"Valid: {result_1.is_valid}")
    print(f"Mentioned: {result_1.mentioned_drugs}")
    print(f"Hallucinated: {result_1.hallucinated_drugs}")
    print(f"Confidence: {result_1.confidence:.2f}")
    print(f"Reason: {result_1.reason}\n")

    # Тест 2: Галлюцинация (упоминает препарат не из контекста)
    print("### ТЕСТ 2: Галлюцинация ###")
    response_2 = "Спасибо! А можно мне ещё Аспирин или Цитрамон?"
    result_2 = checker.check(response_2, retrieved_drugs)
    print(f"Response: {response_2}")
    print(f"Valid: {result_2.is_valid}")
    print(f"Mentioned: {result_2.mentioned_drugs}")
    print(f"Hallucinated: {result_2.hallucinated_drugs}")
    print(f"Confidence: {result_2.confidence:.2f}")
    print(f"Reason: {result_2.reason}\n")

    # Тест 3: Упоминание МНН (допустимо)
    print("### ТЕСТ 3: Упоминание МНН ###")
    response_3 = "Нет, аллергий нет. Ибупрофен мне можно?"
    result_3 = checker.check(response_3, retrieved_drugs)
    print(f"Response: {response_3}")
    print(f"Valid: {result_3.is_valid}")
    print(f"Mentioned: {result_3.mentioned_drugs}")
    print(f"Hallucinated: {result_3.hallucinated_drugs}")
    print(f"Confidence: {result_3.confidence:.2f}")
    print(f"Reason: {result_3.reason}\n")

    # Тест 4: Без упоминания препаратов
    print("### ТЕСТ 4: Без упоминания препаратов ###")
    response_4 = "Нет, аллергий у меня нет."
    result_4 = checker.check(response_4, retrieved_drugs)
    print(f"Response: {response_4}")
    print(f"Valid: {result_4.is_valid}")
    print(f"Mentioned: {result_4.mentioned_drugs}")
    print(f"Confidence: {result_4.confidence:.2f}")
    print(f"Reason: {result_4.reason}\n")

    print("=== Тест завершён ===")
