from __future__ import annotations

import json
from typing import Any, Dict, List

from core.llm_client import llm_client
from models.schemas import LessonSessionState
from .prompts import dialogue_prompt

CLIENT_SCHEMA: Dict[str, Any] = {
    "name": "DialogueTurn",
    "schema": {
        "type": "object",
        "properties": {
            "reply": {"type": "string"},
            "confidence_delta": {"type": "number"},
            "intent": {"type": "string"},
        },
        "required": ["reply", "confidence_delta", "intent"],
    },
}


class DialogueSimulator:
    async def respond(self, session: LessonSessionState) -> Dict[str, Any]:
        transcript_payload = json.dumps(session.transcript, ensure_ascii=False)
        profile = session.patient.profile
        chronic = ", ".join(profile.chronic_conditions) if profile.chronic_conditions else "нет"
        allergies_parts = []
        if profile.liver_impaired:
            allergies_parts.append("заболевание печени")
        if profile.kidney_impaired:
            allergies_parts.append("заболевание почек")
        allergies = ", ".join(allergies_parts) if allergies_parts else "нет"
        prompt = dialogue_prompt.format(
            transcript=transcript_payload,
            mood=session.patient.emotional_state or "нейтральное",
            age=profile.age,
            gender=profile.gender,
            symptoms=", ".join(session.patient.symptoms) if session.patient.symptoms else "не указаны",
            chronic_conditions=chronic,
            allergies=allergies,
            current_medications="нет",
            budget_rub=session.patient.budget_rub or "не указан",
        )
        try:
            raw = await llm_client.complete(
                system_prompt=(
                    "Ты играешь роль пациента аптеки. "
                    "ТОЛЬКО РУССКИЙ ЯЗЫК — никакого английского, китайского или другого. "
                    "Отвечай строго JSON по схеме."
                ),
                user_prompt=prompt,
                schema=CLIENT_SCHEMA,
            )
        except Exception:
            return {
                "reply": "Понятно. А можете подсказать, сколько это будет стоить?",
                "confidence_delta": 0.0,
                "intent": "ask_price",
            }
        if isinstance(raw, str):
            return json.loads(raw)
        return raw


dialogue_simulator = DialogueSimulator()
