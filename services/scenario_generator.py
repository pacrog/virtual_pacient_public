from __future__ import annotations

import json
from typing import Any, Dict

from core.llm_client import llm_client
from models.schemas import PatientState
from .prompts import scenario_prompt


SCENARIO_SCHEMA: Dict[str, Any] = {
    "name": "ScenarioResponse",
    "schema": {
        "type": "object",
        "properties": {
            "complaint": {"type": "string"},
            "appearance": {"type": "string"},
            "mood": {"type": "string"},
            "budget": {"type": "string"},
            "hook": {"type": "string"},
        },
        "required": ["complaint", "appearance", "mood", "budget", "hook"],
    },
}


class ScenarioGenerator:
    async def generate(self, patient: PatientState, drug_name: str) -> Dict[str, str]:
        user_prompt = scenario_prompt.format(
            patient=patient.json(),
        )
        try:
            raw = await llm_client.complete(
                system_prompt="Ты симулируешь клиента аптеки. Верни JSON строго по схеме.",
                user_prompt=user_prompt,
                schema=SCENARIO_SCHEMA,
            )
        except Exception:
            return self._fallback(patient)
        if isinstance(raw, str):
            return json.loads(raw)
        return raw

    def _fallback(self, patient: PatientState, drug_name: str = "") -> Dict[str, str]:
        symptoms = ", ".join(patient.symptoms) if patient.symptoms else "недомогание"
        budget = patient.budget_rub or 600
        return {
            "complaint": f"Здравствуйте. У меня {symptoms}. Посоветуйте что-нибудь, пожалуйста.",
            "appearance": "Уставший посетитель, торопится.",
            "mood": "раздражённый",
            "budget": f"до {budget} руб.",
            "hook": "Если поможет быстрее прийти в себя, возьму ещё что-то для поддержки.",
        }


scenario_generator = ScenarioGenerator()
