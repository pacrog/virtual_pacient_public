"""
Фабрика сценариев.

Принимает тему или список препаратов + кол-во сценариев.
Для каждого сценария:
  1. Получает пул препаратов через HybridRetriever или VidalDB
  2. Генерирует случайные демографии пациента
  3. Вызывает LLM — получает полный сценарий + primary_drug + alternatives
  4. Сохраняет через ScenarioStorage
"""

from __future__ import annotations

import json
import logging
import random
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from core.llm_client import LLMClient, llm_client as _default_llm_client
from kg.drug_graph import DrugGraph, DrugCandidate
from kg.drug_graph import PatientProfile as KGPatientProfile
from models.scenario import (
    AnxietyLevel,
    BehavioralProfile,
    CommunicationStyle,
    DifficultyLevel,
    DisclosureStyle,
    DrugReference,
    EducationalMetadata,
    Gender,
    MedicalHistory,
    MedicalProfile,
    PatientDemographics,
    Scenario,
    ScenarioDrugContext,
)
from services.scenario_storage import ScenarioStorage, scenario_storage as _default_storage

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# JSON-схема для структурированного вывода LLM
# ---------------------------------------------------------------------------

SCENARIO_GENERATION_SCHEMA: Dict[str, Any] = {
    "name": "GeneratedScenario",
    "schema": {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "diagnosis": {"type": "string"},
            "main_symptoms": {"type": "array", "items": {"type": "string"}},
            "additional_symptoms": {
                "type": "object",
                "additionalProperties": {"type": "string"}
            },
            "chronic_conditions": {"type": "array", "items": {"type": "string"}},
            "allergies": {"type": "array", "items": {"type": "string"}},
            "current_medications": {"type": "array", "items": {"type": "string"}},
            "contraindications": {"type": "array", "items": {"type": "string"}},
            "anxiety_level": {"type": "string", "enum": ["low", "medium", "high"]},
            "disclosure_style": {"type": "string", "enum": ["immediately", "gradually"]},
            "communication_style": {
                "type": "string",
                "enum": ["calm", "anxious", "demanding", "polite_concerned"]
            },
            "personality_traits": {"type": "array", "items": {"type": "string"}},
            "difficulty_level": {
                "type": "string",
                "enum": ["beginner", "intermediate", "advanced"]
            },
            "expected_recommendations": {"type": "array", "items": {"type": "string"}},
            "common_mistakes": {"type": "array", "items": {"type": "string"}},
            "learning_objectives": {"type": "array", "items": {"type": "string"}},
            "primary_drug_name": {"type": "string"},
            "primary_drug_rationale": {"type": "string"},
            "alternatives": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "rationale": {"type": "string"}
                    },
                    "required": ["name", "rationale"]
                }
            },
            "contraindicated_drugs": {"type": "array", "items": {"type": "string"}}
        },
        "required": [
            "title", "diagnosis", "main_symptoms", "contraindications",
            "anxiety_level", "disclosure_style", "communication_style",
            "personality_traits", "difficulty_level", "expected_recommendations",
            "common_mistakes", "learning_objectives",
            "primary_drug_name", "primary_drug_rationale",
            "alternatives", "contraindicated_drugs"
        ]
    }
}

# ---------------------------------------------------------------------------
# Демографические профили по уровням сложности
# ---------------------------------------------------------------------------

_DEMO_PROFILES = {
    DifficultyLevel.BEGINNER: {
        "age_range": (18, 40),
        "genders": ["male", "female"],
        "chronic_pool": [],
        "allergy_chance": 0.0,
    },
    DifficultyLevel.INTERMEDIATE: {
        "age_range": (40, 65),
        "genders": ["male", "female"],
        "chronic_pool": ["гипертония", "сахарный диабет 2 типа", "язвенная болезнь желудка"],
        "allergy_chance": 0.3,
    },
    DifficultyLevel.ADVANCED: {
        "age_range": (65, 80),
        "genders": ["male", "female"],
        "chronic_pool": [
            "хроническая сердечная недостаточность",
            "хроническая болезнь почек",
            "бронхиальная астма",
            "атеросклероз",
        ],
        "allergy_chance": 0.5,
    },
}

_ALLERGY_OPTIONS = ["пенициллин", "сульфаниламиды", "аспирин", "ибупрофен", "кодеин"]


def _demographics_to_kg_profile(demographics: Dict[str, Any]) -> KGPatientProfile:
    """Конвертирует демографии в KGPatientProfile для DrugGraph."""
    chronic = demographics.get("chronic_conditions", [])
    return KGPatientProfile(
        pregnant=demographics.get("pregnant", False),
        lactating=demographics.get("breastfeeding", False),
        liver_impairment=any("печен" in c.lower() for c in chronic),
        kidney_impairment=any("почк" in c.lower() or "почеч" in c.lower() for c in chronic),
        is_child=demographics.get("age", 30) < 14,
        is_elderly=demographics.get("age", 30) >= 65,
        otc_only=False,
    )


def _random_demographics(difficulty: DifficultyLevel) -> Dict[str, Any]:
    profile = _DEMO_PROFILES[difficulty]
    age = random.randint(*profile["age_range"])
    gender = random.choice(profile["genders"])
    pregnant = gender == "female" and age < 45 and random.random() < 0.1
    breastfeeding = gender == "female" and age < 40 and not pregnant and random.random() < 0.05

    chronic: List[str] = []
    if profile["chronic_pool"] and random.random() < 0.5:
        n = random.randint(1, min(2, len(profile["chronic_pool"])))
        chronic = random.sample(profile["chronic_pool"], n)

    allergies: List[str] = []
    if random.random() < profile["allergy_chance"]:
        allergies = [random.choice(_ALLERGY_OPTIONS)]

    return {
        "age": age,
        "gender": gender,
        "pregnant": pregnant,
        "breastfeeding": breastfeeding,
        "chronic_conditions": chronic,
        "allergies": allergies,
    }


# ---------------------------------------------------------------------------
# Форматирование пула препаратов для промпта
# ---------------------------------------------------------------------------

def _format_drug_pool(drugs: List[DrugCandidate]) -> str:
    lines = []
    for i, d in enumerate(drugs, 1):
        flags = []
        if d.pregnancy_status == "contraindicated":
            flags.append("КИ при беременности")
        if d.children_status == "contraindicated":
            flags.append("КИ у детей")
        if d.liver_status == "contraindicated":
            flags.append("КИ при НФП")
        if d.kidney_status == "contraindicated":
            flags.append("КИ при НФД")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        lines.append(
            f"{i}. {d.name}{flag_str}\n"
            f"   МНН: {d.molecule or '—'}\n"
            f"   АТХ: {d.atc_code or '—'}\n"
            f"   Показание: {d.icd_name or '—'}\n"
            f"   Рецептурность: {d.prescription_status or '—'}"
        )
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Фабрика
# ---------------------------------------------------------------------------

class ScenarioFactory:
    """
    Генерирует N сценариев по нозологии (МКБ-10) с детерминированным пулом препаратов.

    Использует:
    - DrugGraph для получения пула препаратов по ICD-10 + профилю пациента
    - LLMClient для генерации нарратива сценария
    - ScenarioStorage для сохранения результата
    """

    def __init__(
        self,
        storage: Optional[ScenarioStorage] = None,
        db_path: Optional[str] = None,
        llm: Optional[LLMClient] = None,
    ) -> None:
        self._storage = storage or _default_storage
        self._graph = DrugGraph()
        self._llm = llm or _default_llm_client

    def preview_drug_pool(
        self,
        icd_code: str,
        difficulty: DifficultyLevel,
        kg_profile: Optional[KGPatientProfile] = None,
        pool_size: int = 20,
    ) -> List[DrugCandidate]:
        """Возвращает пул препаратов без генерации сценария (для UI-превью)."""
        profile = kg_profile or KGPatientProfile()
        candidates = self._graph.get_indicated_drugs(icd_code, profile, limit=pool_size * 3)
        # Дедупликация по МНН: один представитель на молекулу
        return _dedupe_by_molecule(candidates, pool_size)

    async def generate(
        self,
        n_scenarios: int,
        difficulty: DifficultyLevel,
        icd_code: str,
        icd_name: str = "",
        kg_profile: Optional[KGPatientProfile] = None,
        pool_size: int = 20,
    ) -> Dict[str, Any]:
        """
        Генерирует n_scenarios сценариев по нозологии icd_code.

        Returns:
            {"generated": int, "errors": int, "ids": List[str]}
        """
        base_profile = kg_profile or KGPatientProfile()
        drug_pool = _dedupe_by_molecule(
            self._graph.get_indicated_drugs(icd_code, base_profile, limit=pool_size * 3),
            pool_size,
        )
        if not drug_pool:
            raise ValueError(f"Пул препаратов пуст для {icd_code} — нет данных в drug_nosologies")

        generated = 0
        errors = 0
        ids: List[str] = []
        last_error: Optional[str] = None
        topic = icd_name or icd_code

        for _ in range(n_scenarios):
            try:
                demographics = _random_demographics(difficulty)
                # Уточняем профиль по случайным демографиям (беременность, возраст и т.д.)
                actual_profile = _demographics_to_kg_profile(demographics)
                # Пересчитываем пул с учётом реальных демографий
                actual_pool = _dedupe_by_molecule(
                    self._graph.get_indicated_drugs(icd_code, actual_profile, limit=pool_size * 3),
                    pool_size,
                ) or drug_pool  # fallback на базовый пул если после фильтрации пусто
                scenario = await self._generate_one(
                    drug_pool=actual_pool,
                    demographics=demographics,
                    difficulty=difficulty,
                    topic=topic,
                    icd_code=icd_code,
                )
                self._storage.save(scenario)
                ids.append(scenario.scenario_id)
                generated += 1
            except Exception as exc:
                logger.error("Ошибка генерации сценария: %s", exc, exc_info=True)
                errors += 1
                last_error = f"{type(exc).__name__}: {exc}"

        return {"generated": generated, "errors": errors, "ids": ids, "last_error": last_error}

    async def _generate_one(
        self,
        drug_pool: List[DrugCandidate],
        demographics: Dict[str, Any],
        difficulty: DifficultyLevel,
        topic: str,
        icd_code: str = "",
    ) -> Scenario:
        """Генерирует один сценарий через LLM."""
        pool_text = _format_drug_pool(drug_pool[:5])

        system_prompt = (
            "Ты — эксперт-фармацевт, создающий образовательные сценарии для обучения студентов. "
            "Генерируй реалистичные, клинически корректные сценарии. "
            "Выбирай препараты только из предоставленного списка. "
            "Верни строго JSON по заданной схеме."
        )

        gender_ru = "мужчина" if demographics["gender"] == "male" else "женщина"
        chronic_str = (
            ", ".join(demographics["chronic_conditions"])
            if demographics["chronic_conditions"]
            else "нет"
        )
        allergy_str = (
            ", ".join(demographics["allergies"]) if demographics["allergies"] else "нет"
        )
        pregnant_str = "да" if demographics["pregnant"] else "нет"

        user_prompt = f"""Создай образовательный сценарий для виртуального пациента в аптеке.

ПРОФИЛЬ ПАЦИЕНТА (задан случайно):
- Возраст: {demographics['age']} лет
- Пол: {gender_ru}
- Беременность: {pregnant_str}
- Хронические заболевания: {chronic_str}
- Аллергии: {allergy_str}
- Тема: {topic}
- Уровень сложности: {difficulty.value}

ДОСТУПНЫЕ ПРЕПАРАТЫ (только из этого списка выбирай primary и alternatives):
{pool_text}

ЗАДАЧА:
1. Создай реалистичный медицинский профиль пациента с симптомами по теме "{topic}"
2. Учти хронические заболевания и аллергии при выборе препаратов
3. Выбери один основной препарат (primary_drug_name) -- лучший вариант для данного пациента
4. Выбери 1-2 альтернативы (alternatives) -- тоже подходящих, но менее приоритетных
5. Укажи противопоказанные препараты из списка (contraindicated_drugs)
6. Сформулируй типичные ошибки студентов для данного случая

Верни ТОЛЬКО JSON (без пояснений) строго в таком формате:
{{
  "title": "Название сценария",
  "diagnosis": "Диагноз пациента",
  "main_symptoms": ["симптом1", "симптом2", "симптом3"],
  "additional_symptoms": {{"ключ": "описание"}},
  "chronic_conditions": ["если есть"],
  "allergies": ["если есть"],
  "current_medications": ["если есть"],
  "contraindications": ["препарат или вещество"],
  "anxiety_level": "low",
  "disclosure_style": "gradually",
  "communication_style": "polite_concerned",
  "personality_traits": ["черта1", "черта2"],
  "difficulty_level": "{difficulty.value}",
  "expected_recommendations": ["рекомендация1"],
  "common_mistakes": ["ошибка1"],
  "learning_objectives": ["цель1"],
  "primary_drug_name": "Название препарата из списка",
  "primary_drug_rationale": "Почему выбран этот препарат",
  "alternatives": [{{"name": "Название", "rationale": "Почему подходит"}}],
  "contraindicated_drugs": ["Название противопоказанного препарата"]
}}"""

        raw = await self._llm.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=SCENARIO_GENERATION_SCHEMA,
            max_tokens=4000,
        )

        logger.debug("LLM raw response (first 500 chars): %s", str(raw)[:500])
        data = _parse_llm_json(raw)
        return self._build_scenario(data, demographics, topic, drug_pool, difficulty, icd_code)

    def _build_scenario(
        self,
        data: Dict,
        demographics: Dict,
        topic: str,
        drug_pool: List[DrugCandidate],
        difficulty: DifficultyLevel,
        icd_code: str = "",
    ) -> Scenario:
        """Собирает Scenario из LLM-ответа и демографий."""
        scenario_id = f"gen_{uuid.uuid4().hex[:12]}"

        # Поиск ID и МНН в VidalDB по имени препарата из пула DrugCandidate
        name_to_id = {d.name: str(d.id) for d in drug_pool}
        name_to_molecule = {d.name: d.molecule for d in drug_pool}

        def make_ref(name: str, rationale: str) -> DrugReference:
            slug = name_to_id.get(name, _slugify(name))
            molecule = name_to_molecule.get(name)
            return DrugReference(name=name, slug=slug, rationale=rationale, molecule=molecule)

        primary = make_ref(
            data.get("primary_drug_name", ""),
            data.get("primary_drug_rationale", ""),
        )
        raw_alts = data.get("alternatives", [])
        alternatives = []
        for a in raw_alts:
            if isinstance(a, dict):
                alternatives.append(make_ref(a.get("name", ""), a.get("rationale", "")))
            elif isinstance(a, str):
                alternatives.append(make_ref(a, ""))

        drug_ctx = ScenarioDrugContext(
            topic=icd_code or topic,
            icd_name=topic if (icd_code and topic != icd_code) else None,
            primary_drug=primary,
            alternatives=alternatives,
            contraindicated=data.get("contraindicated_drugs", []),
        )

        return Scenario(
            scenario_id=scenario_id,
            title=data.get("title", topic),
            medical_profile=MedicalProfile(
                diagnosis=data.get("diagnosis", topic),
                main_symptoms=data.get("main_symptoms", []),
                additional_symptoms=data.get("additional_symptoms", {}),
                medical_history=MedicalHistory(
                    chronic_conditions=demographics["chronic_conditions"],
                    allergies=demographics["allergies"],
                    current_medications=data.get("current_medications", []),
                ),
                contraindications=data.get("contraindications", []),
                patient_demographics=PatientDemographics(
                    age=demographics["age"],
                    gender=Gender(demographics["gender"]),
                    pregnant=demographics["pregnant"],
                    breastfeeding=demographics["breastfeeding"],
                ),
            ),
            behavioral_profile=BehavioralProfile(
                anxiety_level=_safe_enum(AnxietyLevel, data.get("anxiety_level"), "medium"),
                disclosure_style=_safe_enum(DisclosureStyle, data.get("disclosure_style"), "gradually"),
                communication_style=_safe_enum(
                    CommunicationStyle, data.get("communication_style"), "polite_concerned"
                ),
                personality_traits=data.get("personality_traits", []),
            ),
            educational_metadata=EducationalMetadata(
                difficulty_level=difficulty,
                expected_recommendations=data.get("expected_recommendations", []),
                common_mistakes=data.get("common_mistakes", []),
                learning_objectives=data.get("learning_objectives", []),
            ),
            drug_context=drug_ctx,
            created_at=datetime.now(timezone.utc).isoformat(),
        )


def _safe_enum(enum_cls, value, default):
    """Парсит enum-значение с fallback на default при невалидном значении от LLM."""
    try:
        return enum_cls(value)
    except (ValueError, KeyError):
        logger.warning("Невалидное значение enum %s=%r, используем default=%r", enum_cls.__name__, value, default)
        return enum_cls(default)


def _parse_llm_json(raw) -> Dict:
    """Извлекает JSON из ответа LLM.

    Обрабатывает:
    - чистый JSON
    - JSON обёрнутый в markdown ```json...```
    - текст до/после JSON объекта
    """
    if isinstance(raw, dict):
        return raw
    text = str(raw).strip()

    # 1. Убираем markdown code fence
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    # 1.5. Убираем JS-комментарии (// ...) которые GigaChat иногда добавляет.
    # Negative lookbehind (?<!:) защищает https://... URLs внутри строк.
    text = re.sub(r"(?<!:)//[^\n]*", "", text)

    # 2. Пробуем парсить напрямую
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 3. Ищем первый JSON-объект в тексте (от { до последней })
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        candidate = text[brace_start:brace_end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # 4. Если ничего не помогло — логируем и пробрасываем
    logger.error("Failed to parse LLM JSON. Raw (first 1000 chars): %s", text[:1000])
    return json.loads(text)  # raise original error


def _dedupe_by_molecule(candidates: List[DrugCandidate], limit: int) -> List[DrugCandidate]:
    """Один представитель на МНН; препараты без МНН — по одному."""
    seen_molecules: set = set()
    result = []
    for d in candidates:
        key = d.molecule or f"__no_mol_{d.id}"
        if key not in seen_molecules:
            seen_molecules.add(key)
            result.append(d)
        if len(result) >= limit:
            break
    return result


def _slugify(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s-]+", "_", text)
    return text[:40]


scenario_factory = ScenarioFactory()
