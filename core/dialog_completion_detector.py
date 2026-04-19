"""
DialogCompletionDetector - определение естественного завершения диалога.

Анализирует ответ виртуального пациента и определяет, готов ли он завершить консультацию.
"""

import re
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


class DialogCompletionDetector:
    """
    Детектор завершения диалога на основе анализа реплик.

    Определяет естественное завершение диалога когда:
    - Пациент благодарит и прощается
    - Пациент подтверждает понимание и готов уйти
    - Пациент выражает удовлетворённость консультацией
    """

    def __init__(self):
        """Инициализация детектора."""
        # === ПОКУПКА СОВЕРШЕНА ===
        self.purchase_phrases = {
            'куплю', 'возьму', 'беру', 'покупаю', 'купил', 'купила',
            'возьму это', 'беру это', 'подойдёт', 'подойдет',
            'дайте', 'буду брать', 'беру этот'
        }

        # === ОТКАЗ ОТ ПОКУПКИ ===
        self.refusal_phrases = {
            'подумаю', 'посмотрю', 'не уверен', 'не уверена',
            'дорого', 'дороговато', 'не подходит', 'не то',
            'в другой аптеке', 'поищу', 'сравню цены',
            'не буду', 'откажусь', 'наверное нет'
        }

        # === ПРОЩАНИЕ (уход из аптеки) ===
        self.farewell_phrases = {
            'до свидания', 'досвидания', 'пока', 'всего доброго',
            'до встречи', 'прощайте', 'спасибо за помощь',
            'всего хорошего', 'хорошего дня', 'пойду', 'пойду я'
        }

        # === БЛАГОДАРНОСТЬ ===
        self.thanks_phrases = {
            'спасибо', 'благодарю', 'благодарность', 'признателен',
            'признательна', 'вы мне помогли', 'очень помогли'
        }

        # === ФРАЗЫ ПРОДОЛЖЕНИЯ ===
        self.continuation_phrases = {
            'а если', 'а как', 'а что', 'а можно', 'а ещё',
            'ещё вопрос', 'еще вопрос', 'скажите', 'подскажите',
            'расскажите', 'объясните', 'уточните',
            'не понял', 'не поняла', 'непонятно'
        }

        # === СИЛЬНЫЕ ПАТТЕРНЫ ЗАВЕРШЕНИЯ ===
        # Покупка
        self.strong_completion_patterns = [
            r'(спасибо|благодарю).*(куплю|возьму|беру)',
            r'(беру|куплю|возьму).*(спасибо|благодарю)',
            r'(беру|куплю).*(до свидания|пока)',
            r'хорошо.*(беру|куплю|возьму)',

            # Отказ
            r'(спасибо|благодарю).*(подумаю|посмотрю)',
            r'(подумаю|посмотрю).*(до свидания|пока)',
            r'(дорого|дороговато).*(спасибо|благодарю)',

            # Просто уходит
            r'(спасибо|благодарю).*(до свидания|пока|всего)',
            r'до свидания',
            r'всего доброго',
            r'пойду я'
        ]

    def is_dialog_complete(
        self,
        patient_response: str,
        dialog_history: List[Dict],
        min_turns: int = 3
    ) -> Dict:
        """
        Определить, завершён ли диалог естественным образом.

        Args:
            patient_response: Последний ответ виртуального пациента
            dialog_history: История диалога
            min_turns: Минимальное количество реплик для завершения

        Returns:
            {
                'is_complete': bool,
                'confidence': float,  # 0.0-1.0
                'outcome': str,  # 'purchase' | 'refusal' | 'leave' | 'ongoing'
                'reason': str,
                'signals': List[str]  # Обнаруженные сигналы завершения
            }
        """
        # Проверка минимального количества реплик
        if len(dialog_history) < min_turns:
            return {
                'is_complete': False,
                'confidence': 0.0,
                'outcome': 'ongoing',
                'reason': f'Слишком мало реплик ({len(dialog_history)} < {min_turns})',
                'signals': []
            }

        # Нормализуем текст
        normalized = patient_response.lower().strip()

        # Обнаруженные сигналы
        signals = []
        confidence = 0.0
        outcome = 'ongoing'

        # 1. Проверка СИЛЬНЫХ ПАТТЕРНОВ
        for pattern in self.strong_completion_patterns:
            if re.search(pattern, normalized, re.IGNORECASE):
                signals.append(f"Паттерн: {pattern}")
                confidence += 0.6

        # 2. Определение ТИПА ЗАВЕРШЕНИЯ

        # Покупка
        purchase_count = sum(1 for phrase in self.purchase_phrases if phrase in normalized)
        if purchase_count > 0:
            signals.append(f"✅ Покупка: {purchase_count} фраз")
            confidence += 0.4 * purchase_count
            outcome = 'purchase'

        # Отказ
        refusal_count = sum(1 for phrase in self.refusal_phrases if phrase in normalized)
        if refusal_count > 0:
            signals.append(f"❌ Отказ: {refusal_count} фраз")
            confidence += 0.4 * refusal_count
            if outcome != 'purchase':  # Покупка приоритетнее
                outcome = 'refusal'

        # Прощание
        farewell_count = sum(1 for phrase in self.farewell_phrases if phrase in normalized)
        if farewell_count > 0:
            signals.append(f"👋 Прощание: {farewell_count} фраз")
            confidence += 0.3 * farewell_count
            if outcome == 'ongoing':
                outcome = 'leave'

        # Благодарность (усиливает любой исход)
        thanks_count = sum(1 for phrase in self.thanks_phrases if phrase in normalized)
        if thanks_count > 0:
            signals.append(f"💬 Благодарность: {thanks_count}")
            confidence += 0.2 * thanks_count

        # 3. ФРАЗЫ ПРОДОЛЖЕНИЯ (снижают завершение)
        continuation_count = sum(
            1 for phrase in self.continuation_phrases
            if phrase in normalized
        )

        if continuation_count > 0:
            signals.append(f"⚠️ Продолжение: {continuation_count} фраз")
            confidence -= 0.4 * continuation_count
            outcome = 'ongoing'

        # 4. Вопросительный знак = продолжение
        if '?' in patient_response:
            signals.append("❓ Вопрос задан")
            confidence -= 0.3
            outcome = 'ongoing'

        # Ограничиваем confidence
        confidence = max(0.0, min(1.0, confidence))

        # Решение о завершении.
        # Отказ (refusal) диалог НЕ завершает: пациент объясняет причину,
        # студент может предложить альтернативу.
        is_complete = (confidence >= 0.5) and (outcome in ('purchase', 'leave'))

        # Формируем причину
        if is_complete:
            outcome_labels = {
                'purchase': '💰 Покупка совершена',
                'refusal': '🤔 Клиент отказался',
                'leave': '👋 Клиент ушёл'
            }
            reason = outcome_labels.get(outcome, 'Завершение')
        else:
            reason = "🔄 Диалог продолжается"

        return {
            'is_complete': is_complete,
            'confidence': confidence,
            'outcome': outcome,
            'reason': reason,
            'signals': signals
        }

    def analyze_dialog_flow(self, dialog_history: List[Dict]) -> Dict:
        """
        Анализ течения диалога для предсказания завершения.

        Args:
            dialog_history: История диалога

        Returns:
            Статистика диалога
        """
        total_turns = len(dialog_history)
        patient_turns = sum(1 for msg in dialog_history if msg['role'] == 'patient')
        student_turns = sum(1 for msg in dialog_history if msg['role'] == 'student')

        # Средняя длина реплик
        avg_patient_length = sum(
            len(msg['text'].split())
            for msg in dialog_history
            if msg['role'] == 'patient'
        ) / max(patient_turns, 1)

        avg_student_length = sum(
            len(msg['text'].split())
            for msg in dialog_history
            if msg['role'] == 'student'
        ) / max(student_turns, 1)

        # Последние 2 реплики пациента
        last_patient_messages = [
            msg['text'] for msg in dialog_history[-4:]
            if msg['role'] == 'patient'
        ]

        # Детектим повторяющиеся благодарности
        thanks_count = sum(
            1 for msg in last_patient_messages
            if any(w in msg.lower() for w in ['спасибо', 'благодарю'])
        )

        return {
            'total_turns': total_turns,
            'patient_turns': patient_turns,
            'student_turns': student_turns,
            'avg_patient_length': round(avg_patient_length, 1),
            'avg_student_length': round(avg_student_length, 1),
            'recent_thanks_count': thanks_count,
            'ready_to_complete': thanks_count >= 2  # Пациент благодарил 2+ раза
        }


# =============================================================================
# ТЕСТЫ
# =============================================================================

if __name__ == '__main__':
    detector = DialogCompletionDetector()

    print("=== Тест DialogCompletionDetector ===\n")

    # Тест 1: Явное завершение
    print("### ТЕСТ 1: Явное завершение ###")
    response1 = "Спасибо большое! Всё понятно. До свидания!"
    result1 = detector.is_dialog_complete(response1, [{'role': 'patient', 'text': ''}] * 5)
    print(f"Response: {response1}")
    print(f"Complete: {result1['is_complete']} (confidence: {result1['confidence']:.2f})")
    print(f"Reason: {result1['reason']}")
    print(f"Signals: {result1['signals']}\n")

    # Тест 2: Продолжение диалога
    print("### ТЕСТ 2: Продолжение диалога ###")
    response2 = "Спасибо! А если у меня ещё вопрос будет?"
    result2 = detector.is_dialog_complete(response2, [{'role': 'patient', 'text': ''}] * 5)
    print(f"Response: {response2}")
    print(f"Complete: {result2['is_complete']} (confidence: {result2['confidence']:.2f})")
    print(f"Reason: {result2['reason']}\n")

    # Тест 3: Слабые сигналы
    print("### ТЕСТ 3: Слабые сигналы ###")
    response3 = "Хорошо, буду знать."
    result3 = detector.is_dialog_complete(response3, [{'role': 'patient', 'text': ''}] * 5)
    print(f"Response: {response3}")
    print(f"Complete: {result3['is_complete']} (confidence: {result3['confidence']:.2f})")
    print(f"Reason: {result3['reason']}\n")

    # Тест 4: Минимум реплик
    print("### ТЕСТ 4: Слишком мало реплик ###")
    response4 = "Спасибо, до свидания!"
    result4 = detector.is_dialog_complete(response4, [{'role': 'patient', 'text': ''}] * 1)
    print(f"Response: {response4}")
    print(f"Complete: {result4['is_complete']} (confidence: {result4['confidence']:.2f})")
    print(f"Reason: {result4['reason']}\n")

    print("=== Тест завершён ===")
