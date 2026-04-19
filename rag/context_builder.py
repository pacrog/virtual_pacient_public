"""
ContextBuilder для сборки контекста из результатов RAG.

Согласно PDF спецификации:
- Максимум 2000 токенов для контекста
- Топ-5 препаратов из hybrid retrieval
- Форматирование для промпта
"""

from typing import List, Dict, Optional
import re


class ContextBuilder:
    """
    Построитель контекста для промптов LLM.

    Функциональность:
    - Форматирование результатов RAG в читабельный контекст
    - Ограничение размера контекста (макс 2000 токенов)
    - Форматирование истории диалога
    - Подсчёт токенов (приблизительный)
    """

    def __init__(self, max_tokens: int = 2000):
        """
        Инициализация ContextBuilder.

        Args:
            max_tokens: Максимальное количество токенов в контексте
        """
        self.max_tokens = max_tokens

    def build_drugs_context(
        self,
        drugs: List[Dict],
        max_drugs: int = 5
    ) -> str:
        """
        Построить контекст препаратов из результатов RAG.

        Args:
            drugs: Список препаратов из hybrid retrieval
            max_drugs: Максимальное количество препаратов (по умолчанию 5)

        Returns:
            Форматированный контекст препаратов
        """
        if not drugs:
            return "Информация о препаратах отсутствует."

        # Ограничиваем количество
        drugs = drugs[:max_drugs]

        context_parts = []

        for idx, drug in enumerate(drugs, 1):
            drug_info = self._format_drug_info(idx, drug)
            context_parts.append(drug_info)

        # Объединяем и проверяем размер
        full_context = '\n\n'.join(context_parts)

        # Если превышает лимит — обрезаем
        if self._count_tokens(full_context) > self.max_tokens:
            full_context = self._truncate_context(context_parts)

        return full_context

    def build_dialog_history(
        self,
        messages: List[Dict[str, str]],
        max_messages: int = 15
    ) -> str:
        """
        Построить историю диалога.

        Args:
            messages: Список сообщений [{role: 'student'|'patient', text: '...'}]
            max_messages: Максимальное количество последних сообщений (по умолчанию 5)

        Returns:
            Форматированная история диалога
        """
        if not messages:
            return "Диалог только начался."

        # Берём последние N сообщений
        recent_messages = messages[-max_messages:]

        history_lines = []
        for msg in recent_messages:
            role = "Студент-фармацевт" if msg['role'] == 'student' else "Пациент"
            text = msg['text']
            history_lines.append(f"{role}: {text}")

        return '\n'.join(history_lines)

    # =========================================================================
    # ФОРМАТИРОВАНИЕ ПРЕПАРАТОВ
    # =========================================================================

    def _format_drug_info(self, index: int, drug: Dict) -> str:
        """
        Форматировать информацию о препарате.

        Args:
            index: Номер препарата в списке
            drug: Словарь с данными о препарате

        Returns:
            Форматированная строка
        """
        def _trunc(text: str, n: int) -> str:
            return text[:n] + ("..." if len(text) > n else "")

        lines = [f"{index}. {drug.get('name', 'Неизвестный препарат')}"]

        substance = drug.get('molecule') or drug.get('active_substance')
        if substance:
            lines.append(f"   Активное вещество (МНН): {substance}")
        if drug.get('description'):
            lines.append(f"   Описание: {_trunc(drug['description'], 200)}")
        if drug.get('indications'):
            lines.append(f"   Показания: {_trunc(drug['indications'], 300)}")
        if drug.get('contraindications'):
            lines.append(f"   Противопоказания: {_trunc(drug['contraindications'], 300)}")
        if drug.get('dosage'):
            lines.append(f"   Дозировка: {_trunc(drug['dosage'], 200)}")
        if drug.get('prescription_required') is not None:
            status = "по рецепту" if drug['prescription_required'] else "без рецепта (OTC)"
            lines.append(f"   Статус: {status}")
        if drug.get('special_instructions'):
            lines.append(f"   Особые указания: {_trunc(drug['special_instructions'], 200)}")

        return '\n'.join(lines)

    # =========================================================================
    # ТОКЕНЫ И ОБРЕЗКА
    # =========================================================================

    def _count_tokens(self, text: str) -> int:
        """
        Приблизительный подсчёт токенов.

        Используется простое правило: 1 токен ≈ 4 символа для русского текста
        (для точного подсчёта нужен tiktoken, но это оверхед для MVP)

        Args:
            text: Текст для подсчёта

        Returns:
            Примерное количество токенов
        """
        # Очищаем от множественных пробелов
        text = re.sub(r'\s+', ' ', text)

        # 1 токен ≈ 4 символа для русского
        # (для английского обычно 1 токен ≈ 4 буквы, для русского чуть меньше)
        return len(text) // 4

    def _truncate_context(self, context_parts: List[str]) -> str:
        """
        Обрезать контекст до max_tokens.

        Стратегия:
        1. Убираем препараты с конца
        2. Если всё ещё превышает — сокращаем описания

        Args:
            context_parts: Список отформатированных препаратов

        Returns:
            Обрезанный контекст
        """
        result = []
        current_tokens = 0

        for part in context_parts:
            part_tokens = self._count_tokens(part)

            if current_tokens + part_tokens <= self.max_tokens:
                result.append(part)
                current_tokens += part_tokens
            else:
                # Пытаемся сократить этот препарат
                truncated = self._truncate_drug_info(part, self.max_tokens - current_tokens)
                if truncated:
                    result.append(truncated)
                break

        return '\n\n'.join(result)

    def _truncate_drug_info(self, drug_info: str, max_tokens: int) -> Optional[str]:
        """
        Обрезать информацию о препарате до max_tokens.

        Args:
            drug_info: Отформатированная информация о препарате
            max_tokens: Максимальное количество токенов

        Returns:
            Обрезанная информация или None если не влезает даже название
        """
        lines = drug_info.split('\n')

        # Всегда оставляем название (первая строка)
        result = [lines[0]]
        current_tokens = self._count_tokens(lines[0])

        # Приоритет полей (самое важное первым)
        priority_keywords = [
            'Противопоказания:',
            'Показания:',
            'Активное вещество:',
            'Дозировка:',
            'Статус:',
            'Описание:'
        ]

        # Добавляем поля по приоритету
        for keyword in priority_keywords:
            for line in lines[1:]:
                if keyword in line:
                    line_tokens = self._count_tokens(line)
                    if current_tokens + line_tokens <= max_tokens * 4:  # *4 т.к. токены → символы
                        result.append(line)
                        current_tokens += line_tokens
                    break

        return '\n'.join(result) if len(result) > 1 else None


# =============================================================================
# ПРИМЕР ИСПОЛЬЗОВАНИЯ
# =============================================================================

if __name__ == '__main__':
    # Инициализация
    builder = ContextBuilder(max_tokens=2000)

    print("=== ContextBuilder Тест ===\n")

    # Тестовые данные (результаты из RAG)
    test_drugs = [
        {
            'id': 1,
            'name': 'Парацетамол таблетки 500 мг',
            'active_substance': 'Парацетамол',
            'description': 'Жаропонижающее и обезболивающее средство. Оказывает центральное анальгезирующее, жаропонижающее и слабое противовоспалительное действие.',
            'indications': 'Болевой синдром слабой и умеренной интенсивности различного генеза (в т.ч. головная боль, мигрень, зубная боль, невралгия, миалгия, альгодисменорея; боль при травмах, ожогах). Лихорадочный синдром при инфекционно-воспалительных заболеваниях.',
            'contraindications': 'Повышенная чувствительность к парацетамолу. Тяжелые нарушения функции печени и/или почек. Детский возраст до 6 лет (для данной лекарственной формы и дозировки).',
            'dosage': 'Внутрь, взрослым и подросткам с массой тела более 60 кг: разовая доза — 500 мг, максимальная разовая доза — 1 г. Интервал между приемами не менее 4 ч. Максимальная суточная доза — 4 г.',
            'prescription_required': False,
            'score': 0.95
        },
        {
            'id': 2,
            'name': 'Ибупрофен таблетки 400 мг',
            'active_substance': 'Ибупрофен',
            'description': 'НПВС, производное фенилпропионовой кислоты. Оказывает противовоспалительное, анальгезирующее и жаропонижающее действие.',
            'indications': 'Ревматоидный артрит, остеоартроз, анкилозирующий спондилит, подагрический артрит, псориатический артрит. Болевой синдром (головная боль, мигрень, зубная боль, невралгия, миалгия, боль при травмах и ожогах, послеоперационная боль). Лихорадочный синдром.',
            'contraindications': 'Эрозивно-язвенные поражения ЖКТ в фазе обострения, бронхиальная астма, крапивница или ринит, спровоцированные приемом ацетилсалициловой кислоты или других НПВС. Беременность (III триместр), детский возраст до 6 лет.',
            'dosage': 'Внутрь, после еды. Взрослым — по 400 мг 3 раза в сутки. Максимальная суточная доза — 1200 мг.',
            'prescription_required': False,
            'special_instructions': 'Принимать после еды. Не превышать рекомендуемую дозу.',
            'score': 0.87
        },
        {
            'id': 3,
            'name': 'Амброксол сироп 15 мг/5 мл',
            'active_substance': 'Амброксол',
            'description': 'Муколитическое средство, стимулирует пренатальное развитие легких (повышает синтез, секрецию сурфактанта и блокирует его распад).',
            'indications': 'Острые и хронические заболевания дыхательных путей, сопровождающиеся образованием вязкой мокроты: острый и хронический бронхит, пневмония, ХОБЛ, бронхиальная астма с затруднением отхождения мокроты, бронхоэктатическая болезнь.',
            'contraindications': 'Повышенная чувствительность к амброксолу. Язвенная болезнь желудка и двенадцатиперстной кишки в фазе обострения. Беременность (I триместр).',
            'dosage': 'Внутрь, во время еды. Взрослым — 10 мл сиропа (30 мг) 3 раза в день в течение 2-3 дней, затем 10 мл (30 мг) 2 раза в день.',
            'prescription_required': False,
            'score': 0.82
        }
    ]

    # Тестовая история диалога
    test_dialog = [
        {'role': 'student', 'text': 'Здравствуйте! Чем могу помочь?'},
        {'role': 'patient', 'text': 'Здравствуйте, у меня температура и кашель.'},
        {'role': 'student', 'text': 'Как давно у вас эти симптомы?'},
        {'role': 'patient', 'text': 'Третий день уже.'},
        {'role': 'student', 'text': 'Есть ли аллергии на препараты?'},
        {'role': 'patient', 'text': 'Нет, аллергий нет.'},
        {'role': 'student', 'text': 'Принимаете ли сейчас какие-то лекарства?'},
    ]

    # Тест 1: Построение контекста препаратов
    print("### ТЕСТ 1: Контекст препаратов ###\n")
    drugs_context = builder.build_drugs_context(test_drugs, max_drugs=5)
    print(drugs_context)
    print(f"\nПримерное количество токенов: {builder._count_tokens(drugs_context)}")

    # Тест 2: Построение истории диалога
    print("\n### ТЕСТ 2: История диалога ###\n")
    dialog_history = builder.build_dialog_history(test_dialog, max_messages=5)
    print(dialog_history)
    print(f"\nПримерное количество токенов: {builder._count_tokens(dialog_history)}")

    # Тест 3: Обрезка при превышении лимита
    print("\n### ТЕСТ 3: Обрезка при превышении лимита ###\n")
    builder_small = ContextBuilder(max_tokens=500)
    truncated_context = builder_small.build_drugs_context(test_drugs, max_drugs=5)
    print(truncated_context)
    print(f"\nПримерное количество токенов: {builder_small._count_tokens(truncated_context)}")

    print("\n=== Тест завершён ===")
