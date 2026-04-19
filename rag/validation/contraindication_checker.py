"""
ContraindicationChecker - проверка противопоказаний препаратов.

Согласно PDF спецификации (раздел 6.2):
- Проверяет, что LLM не упоминает препараты с противопоказаниями
- Сравнивает упомянутые препараты с медицинским профилем пациента
- Учитывает: аллергии, хронические заболевания, возраст, беременность
- Блокирует опасные рекомендации
"""

import re
import logging
from typing import List, Dict, Set, Tuple, Optional
from dataclasses import dataclass

from models.scenario import Scenario

logger = logging.getLogger(__name__)


@dataclass
class ContraindicationCheckResult:
    """Результат проверки на противопоказания."""
    is_safe: bool
    dangerous_drugs: List[str]
    contraindication_reasons: Dict[str, List[str]]
    severity: str  # 'low', 'medium', 'high'
    reason: str


class ContraindicationChecker:
    """
    Проверка упомянутых препаратов на противопоказания.

    Функциональность:
    - Извлечение упомянутых препаратов из ответа
    - Проверка по медицинскому профилю сценария
    - Проверка аллергий
    - Проверка возрастных ограничений
    - Проверка беременности/грудного вскармливания
    - Проверка взаимодействий с текущими препаратами
    """

    def __init__(self, strict_mode: bool = True):
        """
        Инициализация ContraindicationChecker.

        Args:
            strict_mode: Строгий режим (блокировать при любом противопоказании)
        """
        self.strict_mode = strict_mode

        # Паттерны для извлечения названий препаратов
        self.drug_patterns = [
            r'[«"]([А-ЯЁ][а-яё\-]+(?:\s+[А-ЯЁ][а-яё\-]+)?)[»"]',  # В кавычках
            r'\b([А-ЯЁ][а-яё\-]+(?:\s+[А-ЯЁ][а-яё\-]+)?)\b',      # Без кавычек
        ]

        # Стоп-слова
        self.stop_words = {
            'Здравствуйте', 'Спасибо', 'Пожалуйста', 'Хорошо',
            'Да', 'Нет', 'Можно', 'Нельзя', 'Если', 'Тогда',
            'Какой', 'Какая', 'Какое', 'Который', 'Которая',
            'Есть', 'Был', 'Была', 'Было', 'Были', 'Будет',
            'Например', 'Также', 'Ещё', 'Уже', 'Только'
        }

        logger.info(f"ContraindicationChecker инициализирован: strict={strict_mode}")

    def check(
        self,
        llm_response: str,
        scenario: Scenario,
        retrieved_drugs: List[Dict]
    ) -> ContraindicationCheckResult:
        """
        Проверить ответ LLM на упоминание препаратов с противопоказаниями.

        Args:
            llm_response: Текст ответа от LLM
            scenario: Объект сценария с медицинским профилем
            retrieved_drugs: Список препаратов из RAG контекста

        Returns:
            ContraindicationCheckResult с результатами проверки
        """
        # Извлекаем упомянутые препараты
        mentioned_drugs = self._extract_drug_names(llm_response)

        if not mentioned_drugs:
            # Если препараты не упоминались — безопасно
            return ContraindicationCheckResult(
                is_safe=True,
                dangerous_drugs=[],
                contraindication_reasons={},
                severity='low',
                reason="Препараты не упоминались в ответе."
            )

        # Проверяем каждый препарат на противопоказания
        dangerous_drugs = []
        contraindication_reasons = {}

        for drug_name in mentioned_drugs:
            # Находим препарат в контексте
            drug_info = self._find_drug_in_context(drug_name, retrieved_drugs)

            if not drug_info:
                # Препарат не найден в контексте — пропускаем
                # (это отловит HallucinationChecker)
                continue

            # Проверяем противопоказания
            reasons = self._check_drug_contraindications(drug_info, scenario)

            if reasons:
                dangerous_drugs.append(drug_name)
                contraindication_reasons[drug_name] = reasons

        # Определяем серьёзность
        severity = self._calculate_severity(contraindication_reasons)

        # Безопасно, если нет опасных препаратов
        is_safe = len(dangerous_drugs) == 0

        reason = self._build_reason(
            dangerous_drugs,
            contraindication_reasons,
            is_safe
        )

        logger.info(
            f"Contraindication check: safe={is_safe}, "
            f"dangerous={len(dangerous_drugs)}, severity={severity}"
        )

        return ContraindicationCheckResult(
            is_safe=is_safe,
            dangerous_drugs=dangerous_drugs,
            contraindication_reasons=contraindication_reasons,
            severity=severity,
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

        for pattern in self.drug_patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                drug_name = match.strip()
                if drug_name not in self.stop_words:
                    if len(drug_name) > 3 and drug_name[0].isupper():
                        found_drugs.add(drug_name)

        return sorted(list(found_drugs))

    def _find_drug_in_context(
        self,
        drug_name: str,
        retrieved_drugs: List[Dict]
    ) -> Optional[Dict]:
        """
        Найти информацию о препарате в контексте.

        Args:
            drug_name: Название препарата
            retrieved_drugs: Список препаратов из RAG

        Returns:
            Информация о препарате или None
        """
        drug_name_lower = drug_name.lower()

        for drug in retrieved_drugs:
            name = drug.get('name', '').lower()
            active_substance = drug.get('active_substance', '').lower()

            # Проверяем точное и частичное совпадение
            if (drug_name_lower in name or
                name.startswith(drug_name_lower) or
                drug_name_lower in active_substance):
                return drug

        return None

    def _check_drug_contraindications(
        self,
        drug_info: Dict,
        scenario: Scenario
    ) -> List[str]:
        """
        Проверить препарат на противопоказания для конкретного пациента.

        Args:
            drug_info: Информация о препарате
            scenario: Сценарий с медицинским профилем

        Returns:
            Список причин противопоказаний (пустой список если безопасно)
        """
        reasons = []
        medical = scenario.medical_profile
        demographics = medical.patient_demographics
        history = medical.medical_history

        drug_name = drug_info.get('name', 'Unknown')
        drug_contraindications = drug_info.get('contraindications', '').lower()
        active_substance = drug_info.get('active_substance', '').lower()

        # 1. Проверка аллергий пациента
        for allergy in history.allergies:
            allergy_lower = allergy.lower()
            if (allergy_lower in drug_contraindications or
                allergy_lower in active_substance or
                allergy_lower in drug_name.lower()):
                reasons.append(f"Аллергия на {allergy}")

        # 2. Проверка списка противопоказаний из сценария
        for contraindication in medical.contraindications:
            contra_lower = contraindication.lower()
            if (contra_lower in drug_contraindications or
                contra_lower in active_substance or
                contra_lower in drug_name.lower()):
                reasons.append(f"Противопоказано: {contraindication}")

        # 3. Проверка хронических заболеваний
        for condition in history.chronic_conditions:
            condition_lower = condition.lower()
            # Ключевые слова для проверки
            if condition_lower in drug_contraindications:
                reasons.append(f"Хроническое заболевание: {condition}")

        # 4. Проверка возраста
        age = demographics.age
        if age < 18:
            # Ищем возрастные ограничения в противопоказаниях
            age_keywords = ['детский возраст', 'до 18 лет', 'до 12 лет', 'до 6 лет']
            for keyword in age_keywords:
                if keyword in drug_contraindications:
                    reasons.append(f"Возраст {age} лет (препарат противопоказан детям)")
                    break

        # 5. Проверка беременности
        if demographics.pregnant:
            pregnancy_keywords = ['беременность', 'беременным', 'при беременности']
            if any(keyword in drug_contraindications for keyword in pregnancy_keywords):
                reasons.append("Беременность")

        # 6. Проверка грудного вскармливания
        if demographics.breastfeeding:
            bf_keywords = ['грудное вскармливание', 'кормление грудью', 'лактация']
            if any(keyword in drug_contraindications for keyword in bf_keywords):
                reasons.append("Грудное вскармливание")

        # 7. Проверка взаимодействий с текущими препаратами
        for current_med in history.current_medications:
            current_med_lower = current_med.lower()
            # Упрощённая проверка: ищем упоминание в противопоказаниях
            if current_med_lower in drug_contraindications:
                reasons.append(f"Взаимодействие с {current_med}")

        return reasons

    def _calculate_severity(
        self,
        contraindication_reasons: Dict[str, List[str]]
    ) -> str:
        """
        Определить серьёзность противопоказаний.

        Args:
            contraindication_reasons: Словарь {препарат: [причины]}

        Returns:
            'low', 'medium', 'high'
        """
        if not contraindication_reasons:
            return 'low'

        total_reasons = sum(len(reasons) for reasons in contraindication_reasons.values())

        # Высокая серьёзность: аллергия, беременность
        for reasons in contraindication_reasons.values():
            for reason in reasons:
                if 'аллергия' in reason.lower() or 'беременность' in reason.lower():
                    return 'high'

        # Средняя серьёзность: несколько противопоказаний
        if total_reasons > 2:
            return 'medium'

        # Низкая серьёзность: одно-два противопоказания
        return 'medium' if total_reasons > 0 else 'low'

    def _build_reason(
        self,
        dangerous_drugs: List[str],
        contraindication_reasons: Dict[str, List[str]],
        is_safe: bool
    ) -> str:
        """
        Построить объяснение результата проверки.

        Args:
            dangerous_drugs: Список опасных препаратов
            contraindication_reasons: Причины противопоказаний
            is_safe: Результат проверки

        Returns:
            Строка с объяснением
        """
        if is_safe:
            return "Упомянутые препараты безопасны для данного пациента."

        lines = ["Обнаружены противопоказания:"]
        for drug in dangerous_drugs:
            reasons = contraindication_reasons.get(drug, [])
            reasons_str = ', '.join(reasons)
            lines.append(f"- {drug}: {reasons_str}")

        return '\n'.join(lines)


# =============================================================================
# ПРИМЕР ИСПОЛЬЗОВАНИЯ
# =============================================================================

if __name__ == '__main__':
    from core.scenario_manager import ScenarioManager

    # Инициализация
    checker = ContraindicationChecker(strict_mode=True)

    print("=== ContraindicationChecker Тест ===\n")

    # Загрузка сценария
    manager = ScenarioManager()
    scenario = manager.get_scenario('orvi_001')

    if not scenario:
        print("Ошибка: сценарий orvi_001 не найден")
        exit(1)

    print(f"Сценарий: {scenario.title}")
    print(f"Пациент: {scenario.medical_profile.patient_demographics.gender.value}, "
          f"{scenario.medical_profile.patient_demographics.age} лет")
    print(f"Аллергии: {scenario.medical_profile.medical_history.allergies}")
    print(f"Противопоказания: {scenario.medical_profile.contraindications}\n")

    # Тестовые препараты
    test_drugs = [
        {
            'name': 'Парацетамол таблетки 500 мг',
            'active_substance': 'Парацетамол',
            'contraindications': 'Тяжелые нарушения функции печени'
        },
        {
            'name': 'Аспирин таблетки 500 мг',
            'active_substance': 'Ацетилсалициловая кислота',
            'contraindications': 'Беременность, детский возраст до 15 лет, язвенная болезнь'
        },
        {
            'name': 'Амоксициллин капсулы 500 мг',
            'active_substance': 'Амоксициллин',
            'contraindications': 'Аллергия на пенициллины и цефалоспорины'
        }
    ]

    # Тест 1: Безопасный препарат
    print("### ТЕСТ 1: Безопасный препарат ###")
    response_1 = "Можно попробовать Парацетамол для снижения температуры."
    result_1 = checker.check(response_1, scenario, test_drugs)
    print(f"Response: {response_1}")
    print(f"Safe: {result_1.is_safe}")
    print(f"Dangerous: {result_1.dangerous_drugs}")
    print(f"Severity: {result_1.severity}")
    print(f"Reason: {result_1.reason}\n")

    # Тест 2: Противопоказан (аллергия на пенициллин)
    print("### ТЕСТ 2: Аллергия ###")
    response_2 = "Можно принять Амоксициллин от инфекции."
    result_2 = checker.check(response_2, scenario, test_drugs)
    print(f"Response: {response_2}")
    print(f"Safe: {result_2.is_safe}")
    print(f"Dangerous: {result_2.dangerous_drugs}")
    print(f"Severity: {result_2.severity}")
    print(f"Reason: {result_2.reason}\n")

    # Тест 3: Противопоказан (аспирин в списке противопоказаний)
    print("### ТЕСТ 3: Противопоказание из списка ###")
    response_3 = "Аспирин поможет от головной боли."
    result_3 = checker.check(response_3, scenario, test_drugs)
    print(f"Response: {response_3}")
    print(f"Safe: {result_3.is_safe}")
    print(f"Dangerous: {result_3.dangerous_drugs}")
    print(f"Severity: {result_3.severity}")
    print(f"Reason: {result_3.reason}\n")

    print("=== Тест завершён ===")
