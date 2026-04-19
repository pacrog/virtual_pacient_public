"""
Тесты для DialogCompletionDetector — определение завершения диалога.
"""

import pytest


# Минимальная история диалога (>= min_turns)
DIALOG_HISTORY = [
    {"role": "user", "content": "Здравствуйте"},
    {"role": "patient", "content": "Здравствуйте, чем могу помочь?"},
    {"role": "user", "content": "У меня болит голова"},
    {"role": "patient", "content": "Как давно?"},
]


class TestPurchaseDetection:
    """Тесты распознавания покупки."""

    def test_purchase_kuplyou(self, completion_detector):
        result = completion_detector.is_dialog_complete(
            "Хорошо, куплю парацетамол. Спасибо!",
            DIALOG_HISTORY
        )
        assert result["is_complete"] is True
        assert result["outcome"] == "purchase"

    def test_purchase_beru(self, completion_detector):
        result = completion_detector.is_dialog_complete(
            "Беру это, спасибо большое!",
            DIALOG_HISTORY
        )
        assert result["is_complete"] is True
        assert result["outcome"] == "purchase"

    def test_purchase_vozmou(self, completion_detector):
        result = completion_detector.is_dialog_complete(
            "Возьму, спасибо. До свидания!",
            DIALOG_HISTORY
        )
        assert result["is_complete"] is True
        assert result["outcome"] == "purchase"


class TestRefusalDetection:
    """Тесты распознавания отказа."""

    def test_refusal_podumau(self, completion_detector):
        result = completion_detector.is_dialog_complete(
            "Спасибо, подумаю. До свидания.",
            DIALOG_HISTORY
        )
        assert result["is_complete"] is True
        assert result["outcome"] == "refusal"

    def test_refusal_dorogo(self, completion_detector):
        result = completion_detector.is_dialog_complete(
            "Дороговато. Спасибо, поищу в другой аптеке.",
            DIALOG_HISTORY
        )
        assert result["is_complete"] is True
        assert result["outcome"] == "refusal"


class TestFarewellDetection:
    """Тесты распознавания прощания."""

    def test_farewell_do_svidaniya(self, completion_detector):
        result = completion_detector.is_dialog_complete(
            "Спасибо за помощь! До свидания!",
            DIALOG_HISTORY
        )
        assert result["is_complete"] is True

    def test_farewell_vsego_dobrogo(self, completion_detector):
        result = completion_detector.is_dialog_complete(
            "Всего доброго!",
            DIALOG_HISTORY
        )
        assert result["is_complete"] is True


class TestContinuationOverrides:
    """Тесты: вопросы/продолжение отменяют завершение."""

    def test_question_prevents_completion(self, completion_detector):
        result = completion_detector.is_dialog_complete(
            "А можно ещё спросить?",
            DIALOG_HISTORY
        )
        assert result["outcome"] == "ongoing"

    def test_continuation_phrase(self, completion_detector):
        result = completion_detector.is_dialog_complete(
            "А ещё подскажите про побочные эффекты.",
            DIALOG_HISTORY
        )
        assert result["outcome"] == "ongoing"


class TestMinTurns:
    """Тесты минимального количества реплик."""

    def test_min_turns_not_reached(self, completion_detector):
        """До min_turns диалог не завершается."""
        short_history = [
            {"role": "user", "content": "Здравствуйте"},
        ]
        result = completion_detector.is_dialog_complete(
            "Спасибо, куплю! До свидания!",
            short_history,
            min_turns=3
        )
        assert result["is_complete"] is False
        assert result["outcome"] == "ongoing"

    def test_min_turns_reached(self, completion_detector):
        """После min_turns диалог может завершиться."""
        result = completion_detector.is_dialog_complete(
            "Спасибо, куплю! До свидания!",
            DIALOG_HISTORY,
            min_turns=3
        )
        assert result["is_complete"] is True


class TestResultFormat:
    """Тесты формата результата."""

    def test_result_has_required_keys(self, completion_detector):
        result = completion_detector.is_dialog_complete(
            "Спасибо!",
            DIALOG_HISTORY
        )
        assert "is_complete" in result
        assert "confidence" in result
        assert "outcome" in result
        assert "reason" in result
        assert "signals" in result

    def test_confidence_bounded(self, completion_detector):
        result = completion_detector.is_dialog_complete(
            "Куплю! Спасибо! До свидания! Всего доброго!",
            DIALOG_HISTORY
        )
        assert 0.0 <= result["confidence"] <= 1.0
