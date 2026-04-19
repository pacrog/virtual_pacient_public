from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class PatientProfile(BaseModel):
    age: int
    gender: str
    pregnancy_status: Optional[str] = None
    chronic_conditions: List[str] = []
    liver_impaired: bool = False
    kidney_impaired: bool = False


class PatientState(BaseModel):
    profile: PatientProfile
    symptoms: List[str]
    budget_rub: Optional[int] = None
    preference_forms: List[str] = []
    emotional_state: Optional[str] = None
    trust_score: float = 0.5

    class Config:
        json_schema_extra = {
            "patient_state": {
                "type": "object",
                "properties": {
                    "profile": {"$ref": "#/definitions/PatientProfile"},
                    "symptoms": {"type": "array", "items": {"type": "string"}},
                    "budget_rub": {"type": ["integer", "null"]},
                    "preference_forms": {"type": "array", "items": {"type": "string"}},
                    "emotional_state": {"type": ["string", "null"]},
                    "trust_score": {"type": "number"},
                },
            }
        }


class DrugSelectionInput(BaseModel):
    patient: PatientState
    topic_id: str
    strategy_id: str
    category: str
    allow_otc_only: bool = True

    class Config:
        json_schema_extra = {
            "drug_selection_input": {
                "type": "object",
                "properties": {
                    "patient": {"$ref": "#/definitions/PatientState"},
                    "topic_id": {"type": "string"},
                    "strategy_id": {"type": "string"},
                    "category": {"type": "string"},
                    "allow_otc_only": {"type": "boolean"},
                },
            }
        }


class ScenarioNodeType(str, Enum):
    CLIENT = "client"
    PHARMACIST = "pharmacist"


class ScenarioNode(BaseModel):
    node_id: str
    speaker: ScenarioNodeType
    text: str
    expected_flags: List[str] = []
    next_node: Optional[str] = None
    branches: Dict[str, str] = {}


class LessonSessionState(BaseModel):
    session_id: str
    student_id: str
    patient: PatientState
    active_node: str
    fulfilled_flags: List[str] = []
    selected_drug_slug: Optional[str] = None
    upsell_slug: Optional[str] = None
    transcript: List[Dict[str, str]] = []
    scenario_id: Optional[str] = None
    # P3: cumulative drug context across turns (avoids losing context each turn)
    drug_context_cache: List[Dict] = []
    # P4: soft-FSM turn counter used for phase hints
    turn_count: int = 0
    # accumulated list of drug names the patient explicitly agreed to buy
    agreed_drugs: List[str] = []

    class Config:
        json_schema_extra = {
            "lesson_session_state": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "student_id": {"type": "string"},
                    "patient": {"$ref": "#/definitions/PatientState"},
                    "active_node": {"type": "string"},
                    "fulfilled_flags": {"type": "array", "items": {"type": "string"}},
                    "selected_drug_slug": {"type": ["string", "null"]},
                    "upsell_slug": {"type": ["string", "null"]},
                    "transcript": {
                        "type": "array",
                        "items": {"type": "object", "properties": {"role": {"type": "string"}, "text": {"type": "string"}}},
                    },
                },
            }
        }


class EvaluationResult(BaseModel):
    session_id: str
    clinical_score: int = Field(ge=0, le=100)
    pharmacy_score: int = Field(ge=0, le=100)
    communication_score: int = Field(ge=0, le=100)
    upsell_score: int = Field(ge=0, le=100)
    flags: Dict[str, bool]
    feedback: Dict[str, str]

    class Config:
        json_schema_extra = {
            "evaluation_result": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "clinical_score": {"type": "integer"},
                    "pharmacy_score": {"type": "integer"},
                    "communication_score": {"type": "integer"},
                    "upsell_score": {"type": "integer"},
                    "flags": {"type": "object", "additionalProperties": {"type": "boolean"}},
                    "feedback": {"type": "object", "additionalProperties": {"type": "string"}},
                },
            }
        }

