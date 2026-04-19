from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException, Query

from models.schemas import (
    DrugSelectionInput,
    EvaluationResult,
    LessonSessionState,
)
from pydantic import BaseModel

from services.lesson_service import (
    complete_lesson as svc_complete,
    initialize_lesson as svc_init,
    initialize_lesson_from_scenario as svc_init_from_scenario,
    process_turn as svc_turn,
    build_demo_payload,
    DEMO_SCENARIO,
    DEMO_DIALOGUE,
    DEMO_EVAL,
)
from services.state_machine import state_machine

router = APIRouter(prefix="/lesson", tags=["lesson"])


@router.post("/init", response_model=LessonSessionState)
async def init_lesson(payload: DrugSelectionInput) -> LessonSessionState:
    return await svc_init(payload)


@router.get("/demo", response_model=dict)
async def demo_lesson() -> dict:
    patient_payload = build_demo_payload()
    scenario = {
        "intro": DEMO_SCENARIO,
        "transcript": DEMO_DIALOGUE,
        "evaluation": DEMO_EVAL,
    }
    return {"patient": patient_payload.patient, "scenario": scenario}


@router.post("/turn", response_model=LessonSessionState)
async def lesson_turn(
    session_id: str,
    text: str = Query(..., min_length=1, description="Реплика фармацевта (не может быть пустой)"),
) -> LessonSessionState:
    try:
        return await svc_turn(session_id, text)
    except ValueError:
        raise HTTPException(status_code=404, detail="session not found")


@router.post("/complete", response_model=EvaluationResult)
async def complete_lesson(session_id: str) -> EvaluationResult:
    try:
        return await svc_complete(session_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="session not found")


class InitFromScenarioRequest(BaseModel):
    scenario_id: str
    student_id: str = "student"


@router.post("/init-from-scenario", response_model=LessonSessionState,
             summary="Начать урок из pre-generated сценария")
async def init_lesson_from_scenario(payload: InitFromScenarioRequest) -> LessonSessionState:
    """
    Модуль 2: студент выбрал сценарий → инициализируется сессия
    с полным медицинским профилем и контекстом препаратов.
    """
    try:
        return await svc_init_from_scenario(payload.scenario_id, payload.student_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
