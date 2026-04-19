"""
PromptBuilder для заполнения шаблонов промптов данными из сценариев.

Согласно PDF спецификации (раздел 5: Prompt Engineering).
"""

from pathlib import Path
from typing import List, Dict, Optional

from models.scenario import (
    Scenario, PersonaAxes, PersonalityType, LanguageProficiency,
    RecallLevel, ConfusionLevel,
)


class PromptBuilder:
    """
    Построитель промптов для LLM генерации реплик виртуального пациента.

    Функциональность:
    - Загрузка шаблонов из текстовых файлов
    - Заполнение переменных данными из сценариев
    - Форматирование контекста препаратов
    - Форматирование истории диалога
    """

    def __init__(self, prompts_dir: Optional[Path] = None):
        """
        Инициализация PromptBuilder.

        Args:
            prompts_dir: Директория с шаблонами промптов.
                        Если None, использует app/data/prompts/
        """
        if prompts_dir is None:
            rag_dir = Path(__file__).parent
            prompts_dir = rag_dir / 'data' / 'prompts'

        self.prompts_dir = Path(prompts_dir)

        # Загружаем шаблоны
        self.system_template = self._load_template('system_prompt.txt')
        self.user_template = self._load_template('user_prompt.txt')

    def _load_template(self, filename: str) -> str:
        """
        Загрузить шаблон из файла.

        Args:
            filename: Имя файла шаблона

        Returns:
            Содержимое шаблона

        Raises:
            FileNotFoundError: Файл не найден
        """
        template_path = self.prompts_dir / filename

        if not template_path.exists():
            raise FileNotFoundError(f"Шаблон не найден: {template_path}")

        with open(template_path, 'r', encoding='utf-8') as f:
            return f.read()

    def build_system_prompt(
        self,
        scenario: Scenario,
        dialog_history: str = "",
        student_message: str = "",
        budget_rub: Optional[int] = None,
        cart: str = "пока ничего",
    ) -> str:
        """
        Построить system prompt для LLM.

        Args:
            scenario: Объект сценария
            drugs_context: Контекст препаратов из RAG (топ-5)
            dialog_history: История диалога (последние 5 реплик)
            student_message: Текущее сообщение студента-фармацевта

        Returns:
            Заполненный system prompt
        """
        # Извлекаем данные из сценария
        medical = scenario.medical_profile
        behavioral = scenario.behavioral_profile
        demographics = medical.patient_demographics
        history = medical.medical_history

        # Формируем строки для списков
        main_symptoms_str = ', '.join(medical.main_symptoms)
        additional_symptoms_str = self._format_additional_symptoms(
            medical.additional_symptoms
        )
        contraindications_str = ', '.join(medical.contraindications) if medical.contraindications else 'нет'
        allergies_str = ', '.join(history.allergies) if history.allergies else 'нет'
        medications_str = ', '.join(history.current_medications) if history.current_medications else 'нет'
        chronic_str = ', '.join(history.chronic_conditions) if history.chronic_conditions else 'нет'
        traits_str = ', '.join(behavioral.personality_traits)

        # Формируем когнитивный профиль
        cog = behavioral.cognitive_profile
        cog_lines = []
        if cog.core_beliefs:
            cog_lines.append(f"   - Убеждения: {', '.join(cog.core_beliefs)}")
        if cog.fears:
            cog_lines.append(f"   - Страхи: {', '.join(cog.fears)}")
        if cog.expectations:
            cog_lines.append(f"   - Ожидания: {', '.join(cog.expectations)}")
        if cog.knowledge_gaps:
            cog_lines.append(f"   - Не знает: {', '.join(cog.knowledge_gaps)}")
        cognitive_str = '\n'.join(cog_lines) if cog_lines else ""

        # Формируем оси персоны
        persona_axes_str = self._format_persona_axes(behavioral.persona_axes)

        budget_str = f"{budget_rub}" if budget_rub is not None else "не указан"

        # Заполняем шаблон
        prompt = self.system_template.format(
            age=demographics.age,
            gender=self._translate_gender(demographics.gender.value),
            main_symptoms=main_symptoms_str,
            additional_symptoms=additional_symptoms_str,
            contraindications=contraindications_str,
            allergies=allergies_str,
            current_medications=medications_str,
            chronic_conditions=chronic_str,
            anxiety_level=self._translate_anxiety(behavioral.anxiety_level.value),
            communication_style=self._translate_communication_style(
                behavioral.communication_style.value
            ),
            disclosure_style=self._translate_disclosure_style(
                behavioral.disclosure_style.value
            ),
            personality_traits=traits_str,
            cognitive_profile=cognitive_str,
            persona_axes=persona_axes_str,
            budget_rub=budget_str,
            dialog_history=dialog_history or "Диалог только начался.",
            student_message=student_message,
            cart=cart,
        )

        return prompt

    def build_user_prompt(
        self,
        scenario: Scenario,
        dialog_history: str,
        student_message: str
    ) -> str:
        """
        Построить user prompt для LLM.

        Args:
            scenario: Объект сценария
            drugs_context: Контекст препаратов из RAG
            dialog_history: История диалога
            student_message: Текущее сообщение студента

        Returns:
            Заполненный user prompt

        Note:
            expected_recommendations и common_mistakes больше НЕ передаются
            в промпт пациента. Они используются только для evaluation (оценки студента).
            Пациент должен реагировать на реальные слова студента, а не следовать сценарию.
        """
        # Заполняем шаблон БЕЗ expected_recommendations и common_mistakes
        prompt = self.user_template.format(
            dialog_history=dialog_history or "Диалог только начался.",
            student_message=student_message
        )

        return prompt

    # =========================================================================
    # HELPER METHODS
    # =========================================================================

    def _format_persona_axes(self, axes: PersonaAxes) -> str:
        """
        Форматировать оси персоны в блок поведенческих инструкций.

        Основано на PatientSIM (NeurIPS 2025), Appendix B, Tables B3-B6,
        адаптировано для контекста аптечного консультирования.
        """
        lines = []

        personality_rules = {
            PersonalityType.NEUTRAL: "Отвечай кратко и по делу, без лишних эмоций и деталей.",
            PersonalityType.DISTRUSTFUL: (
                "Сомневайся в советах фармацевта. Ссылайся на то, что читал в интернете или"
                " слышал от знакомых. Скептически относись к рекомендациям."
            ),
            PersonalityType.IMPATIENT: (
                "Раздражайся, если разговор затягивается. Хочешь быстрый ответ."
                " Реагируй с нетерпением на лишние вопросы."
            ),
            PersonalityType.OVERANXIOUS: (
                "Описывай даже мелкие симптомы как очень серьёзные. Бойся страшного диагноза."
                " Постоянно переспрашивай и уточняй."
            ),
            PersonalityType.OVERLY_POSITIVE: (
                "Преуменьшай симптомы. Настроен оптимистично."
                " Считаешь, что само пройдёт и не стоит переживать."
            ),
            PersonalityType.VERBOSE: (
                "Рассказывай много лишних деталей даже на простые вопросы."
                " Трудно остановиться — всегда есть что добавить."
            ),
        }

        language_rules = {
            LanguageProficiency.BASIC: (
                "Говори просто, короткими фразами. Часто не понимай медицинских слов —"
                " проси объяснить проще, на обычном языке."
            ),
            LanguageProficiency.INTERMEDIATE: (
                "Говори бытовым языком, без медицинских терминов."
                " Если фармацевт говорит непонятно — переспроси."
            ),
            LanguageProficiency.ADVANCED: (
                "Говори грамотно. Можешь использовать медицинские термины."
                " Точно формулируй жалобы."
            ),
        }

        recall_rules = {
            RecallLevel.HIGH: (
                "Точно помни свои аллергии, препараты, хронические болезни."
                " Называй конкретные названия и дозировки."
            ),
            RecallLevel.LOW: (
                "Часто не помни точно — какие таблетки пьёшь, на что аллергия,"
                " какие хронические болезни. Говори 'что-то там было, не помню точно'."
            ),
        }

        confusion_rules = {
            ConfusionLevel.NORMAL: "Понимай вопросы фармацевта, отвечай последовательно.",
            ConfusionLevel.HIGH: (
                "Путайся в вопросах. Иногда повторяй одно и то же. Тяжело сосредоточиться."
                " Постепенно проясняйся по ходу разговора."
            ),
        }

        lines.append(f"   - Характер: {personality_rules[axes.personality]}")
        lines.append(f"   - Речь: {language_rules[axes.language_proficiency]}")
        lines.append(f"   - Память: {recall_rules[axes.recall_level]}")
        if axes.confusion_level == ConfusionLevel.HIGH:
            lines.append(f"   - Состояние: {confusion_rules[axes.confusion_level]}")

        return '\n'.join(lines)

    def _format_additional_symptoms(self, symptoms: Dict[str, str]) -> str:
        """
        Форматировать дополнительные симптомы в читабельный вид.

        Args:
            symptoms: Словарь {ключ: описание}

        Returns:
            Форматированная строка
        """
        if not symptoms:
            return "нет дополнительных симптомов"

        lines = []
        for key, value in symptoms.items():
            # Убираем "если_спросят_" из ключа для читабельности
            clean_key = key.replace('если_спросят_', '').replace('_', ' ')
            lines.append(f"- {clean_key}: {value}")

        return '\n'.join(lines)

    def _format_list(self, items: List[str]) -> str:
        """
        Форматировать список в буллет-поинты.

        Args:
            items: Список строк

        Returns:
            Форматированная строка с буллет-поинтами
        """
        if not items:
            return "нет"

        return '\n'.join([f"- {item}" for item in items])

    def _translate_gender(self, gender: str) -> str:
        """Перевести пол на русский."""
        mapping = {
            'male': 'мужской',
            'female': 'женский'
        }
        return mapping.get(gender, gender)

    def _translate_anxiety(self, level: str) -> str:
        """Перевести уровень тревожности на русский."""
        mapping = {
            'low': 'низкий (спокойный, уверенный)',
            'medium': 'средний (немного обеспокоенный)',
            'high': 'высокий (очень взволнованный, тревожный)'
        }
        return mapping.get(level, level)

    def _translate_communication_style(self, style: str) -> str:
        """Перевести стиль общения на русский."""
        mapping = {
            'calm': 'спокойный, деловой',
            'anxious': 'взволнованный, беспокойный',
            'demanding': 'требовательный, настойчивый',
            'polite_concerned': 'вежливый и обеспокоенный'
        }
        return mapping.get(style, style)

    def _translate_disclosure_style(self, style: str) -> str:
        """Перевести стиль раскрытия информации на русский."""
        mapping = {
            'immediately': 'сразу рассказывает всё',
            'gradually': 'постепенно, отвечает только на прямые вопросы'
        }
        return mapping.get(style, style)


# =============================================================================
# ПРИМЕР ИСПОЛЬЗОВАНИЯ
# =============================================================================

if __name__ == '__main__':
    import json

    # Инициализация
    builder = PromptBuilder()

    print("=== PromptBuilder Тест ===\n")

    # Загрузка тестового сценария
    from core.scenario_manager import ScenarioManager

    manager = ScenarioManager()
    scenario = manager.get_scenario('orvi_001')

    if not scenario:
        print("Ошибка: сценарий orvi_001 не найден")
        exit(1)

    # Тестовые данные
    drugs_context = """
    1. Парацетамол таблетки 500 мг
       - Показания: жаропонижающее, обезболивающее
       - Противопоказания: печёночная недостаточность
       - Дозировка: по 1 таблетке до 4 раз в день

    2. Ринза порошок
       - Показания: ОРВИ, грипп
       - Содержит: парацетамол, фенилэфрин, аскорбиновая кислота
       - Противопоказания: беременность, гипертония
    """

    dialog_history = """
    Студент: Здравствуйте! Чем могу помочь?
    Пациент: Здравствуйте, у меня температура 38.5, насморк, голова болит...
    Студент: Как давно у вас эти симптомы?
    Пациент: С вчерашнего вечера началось.
    """

    student_message = "Есть ли у вас аллергии на какие-либо препараты?"

    # Построение промптов
    print("1. System Prompt:\n")
    system_prompt = builder.build_system_prompt(
        scenario=scenario,
        drugs_context=drugs_context,
        dialog_history=dialog_history,
        student_message=student_message
    )
    print(system_prompt[:500] + "...\n")

    print("\n2. User Prompt:\n")
    user_prompt = builder.build_user_prompt(
        scenario=scenario,
        drugs_context=drugs_context,
        dialog_history=dialog_history,
        student_message=student_message
    )
    print(user_prompt[:500] + "...\n")

    print("\n=== Тест завершён ===")
