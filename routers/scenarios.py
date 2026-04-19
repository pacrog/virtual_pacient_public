"""
API роутер для работы со сценариями.

Модуль 1 (преподаватель/генерация):
  POST /scenarios/generate  — сгенерировать N сценариев

Модуль 2 (студент/просмотр):
  GET  /scenarios/topics             — список тем
  GET  /scenarios/topic/{topic}      — сценарии по теме
  GET  /scenarios/{scenario_id}      — полный сценарий
  DELETE /scenarios/{scenario_id}    — удалить сценарий
"""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from models.scenario import DifficultyLevel, Scenario
from services.scenario_factory import scenario_factory
from services.scenario_storage import scenario_storage

router = APIRouter(prefix="/scenarios", tags=["scenarios"])


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class GenerateRequest(BaseModel):
    icd_code: str
    icd_name: str = ""
    n_scenarios: int = 1
    difficulty: DifficultyLevel = DifficultyLevel.BEGINNER

    class Config:
        json_schema_extra = {
            "example": {
                "icd_code": "J06.9",
                "icd_name": "ОРВИ",
                "n_scenarios": 3,
                "difficulty": "intermediate"
            }
        }


class GenerateResponse(BaseModel):
    generated: int
    errors: int
    ids: List[str]


class ScenarioSummaryResponse(BaseModel):
    id: str
    title: str
    difficulty: str
    created_at: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/generate", response_model=GenerateResponse, summary="Генерировать сценарии")
async def generate_scenarios(payload: GenerateRequest) -> GenerateResponse:
    """
    Модуль 1: генерирует N сценариев для темы или набора препаратов.
    Сохраняет результаты в scenarios.db.
    """
    if payload.n_scenarios < 1 or payload.n_scenarios > 20:
        raise HTTPException(status_code=422, detail="n_scenarios: от 1 до 20")

    result = await scenario_factory.generate(
        n_scenarios=payload.n_scenarios,
        difficulty=payload.difficulty,
        icd_code=payload.icd_code,
        icd_name=payload.icd_name,
    )
    return GenerateResponse(**result)


@router.get("/topics", response_model=List[str], summary="Список доступных тем")
def list_topics() -> List[str]:
    """Возвращает темы, для которых есть хотя бы один сгенерированный сценарий."""
    return scenario_storage.list_topics()


@router.get(
    "/topic/{topic}",
    response_model=List[ScenarioSummaryResponse],
    summary="Сценарии по теме"
)
def list_by_topic(topic: str) -> List[ScenarioSummaryResponse]:
    """Модуль 2: студент видит список сценариев для выбранной темы."""
    summaries = scenario_storage.list_by_topic(topic)
    if not summaries:
        raise HTTPException(status_code=404, detail=f"Сценарии по теме '{topic}' не найдены")
    return [ScenarioSummaryResponse(**s.to_dict()) for s in summaries]


@router.get("/{scenario_id}", response_model=Scenario, summary="Полный сценарий")
def get_scenario(scenario_id: str) -> Scenario:
    scenario = scenario_storage.get(scenario_id)
    if scenario is None:
        raise HTTPException(status_code=404, detail="Сценарий не найден")
    return scenario


@router.delete("/{scenario_id}", summary="Удалить сценарий")
def delete_scenario(scenario_id: str) -> dict:
    deleted = scenario_storage.delete(scenario_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Сценарий не найден")
    return {"deleted": scenario_id}
