from __future__ import annotations

import logging
import re
import uuid
from typing import List, Optional

from models.scenario import Scenario
from models.schemas import DrugSelectionInput, EvaluationResult, LessonSessionState, PatientProfile, PatientState
from .dialogue_simulator import dialogue_simulator
from .drug_selector import drug_selector
from .scenario_generator import scenario_generator
from .scenario_storage import scenario_storage
from .state_machine import state_machine

logger = logging.getLogger(__name__)


async def initialize_lesson(payload: DrugSelectionInput) -> LessonSessionState:
    drug, complementary = await drug_selector.select(payload)
    scenario = await scenario_generator.generate(payload.patient, drug.name)
    session = LessonSessionState(
        session_id=str(uuid.uuid4()),
        student_id="stub",
        patient=payload.patient,
        active_node="greeting",
        fulfilled_flags=[],
        transcript=[{"role": "client", "text": scenario["complaint"]}],
    )
    session.selected_drug_slug = drug.slug
    await state_machine.save(session)
    return session


async def complete_lesson(session_id: str) -> EvaluationResult:
    state = await state_machine.load(session_id)
    if not state:
        raise ValueError("session not found")
    await state_machine.delete(session_id)
    raise NotImplementedError(
        "Legacy complete_lesson is removed. Use scenario_judge.judge() with dialog_history and scenario."
    )


# ---------------------------------------------------------------------------
# Модуль 2: диалог на основе pre-generated сценария
# ---------------------------------------------------------------------------

async def initialize_lesson_from_scenario(
    scenario_id: str,
    student_id: str,
) -> LessonSessionState:
    """
    Инициализирует урок из pre-generated сценария.

    Вместо бизнес-логики drug_selector — берёт готовый сценарий из БД.
    Первая реплика пациента формируется из main_symptoms сценария.
    """
    scenario = scenario_storage.get(scenario_id)
    if not scenario:
        raise ValueError(f"Сценарий не найден: {scenario_id}")

    medical = scenario.medical_profile
    demo = medical.patient_demographics

    patient = PatientState(
        profile=PatientProfile(
            age=demo.age,
            gender=demo.gender.value,
            pregnancy_status="беременна" if demo.pregnant else None,
            chronic_conditions=medical.medical_history.chronic_conditions,
            liver_impaired=False,
            kidney_impaired=False,
        ),
        symptoms=medical.main_symptoms,
        budget_rub=None,
        emotional_state=scenario.behavioral_profile.communication_style.value,
        trust_score=0.5,
    )

    symptoms_str = ", ".join(medical.main_symptoms[:3])
    opening = f"Здравствуйте. У меня {symptoms_str}. Посоветуйте что-нибудь, пожалуйста."

    # P3: preload scenario drugs so they are available from the very first turn
    initial_drug_cache = _get_scenario_drug_dicts(scenario)

    session = LessonSessionState(
        session_id=str(uuid.uuid4()),
        student_id=student_id,
        patient=patient,
        active_node="greeting",
        fulfilled_flags=[],
        transcript=[{"role": "client", "text": opening}],
        scenario_id=scenario_id,
        drug_context_cache=initial_drug_cache,
    )
    await state_machine.save(session)
    return session


async def process_turn(session_id: str, text: str) -> LessonSessionState:
    state = await state_machine.load(session_id)
    if not state:
        raise ValueError("session not found")
    state.transcript.append({"role": "pharmacist", "text": text})

    reply = await _get_sanitized_reply(state, text)

    state.patient.trust_score = max(0.0, min(1.0, state.patient.trust_score + reply["confidence_delta"]))
    state.transcript.append({"role": "client", "text": reply["reply"]})

    accepted = reply.get("drugs_accepted") or []
    if accepted:
        existing_lower = {d.lower() for d in state.agreed_drugs}
        for drug in accepted:
            if drug.strip() and drug.lower() not in existing_lower:
                state.agreed_drugs.append(drug.strip())
                existing_lower.add(drug.lower())

    await state_machine.save(state)
    return state


async def _process_turn_with_scenario(
    state: LessonSessionState,
    pharmacist_text: str,
) -> dict:
    """
    Генерирует ответ пациента с полным контекстом:
    сценарий (профиль + противопоказания) + кумулятивный RAG-кэш + альтернативы.

    P3: используется кумулятивный drug_context_cache вместо пересборки на каждом ходу.
    P4: в промпт добавляется подсказка текущей фазы диалога.
    """
    from rag.context_builder import ContextBuilder
    from rag.prompt_builder import PromptBuilder
    from core.llm_client import llm_client

    scenario = scenario_storage.get(state.scenario_id)
    if not scenario:
        logger.warning("Сценарий %s не найден, fallback на dialogue_simulator", state.scenario_id)
        return await dialogue_simulator.respond(state)

    context_builder = ContextBuilder()
    prompt_builder = PromptBuilder()

    # P3: RAG запрос каждый ход, новые препараты добавляются в кумулятивный кэш.
    # Дедупликация по имени происходит в _merge_drug_lists.
    new_drugs = await _retrieve_drugs_for_turn(pharmacist_text)
    if new_drugs:
        prev_count = len(state.drug_context_cache)
        state.drug_context_cache = _merge_drug_lists(state.drug_context_cache, new_drugs)
        added = len(state.drug_context_cache) - prev_count
        if added:
            logger.debug("RAG cache: +%d drugs, total=%d", added, len(state.drug_context_cache))

    drugs_context = context_builder.build_drugs_context(state.drug_context_cache, max_drugs=7)
    dialog_history = context_builder.build_dialog_history(state.transcript)
    cart = ", ".join(state.agreed_drugs) if state.agreed_drugs else "пока ничего"

    system_prompt = prompt_builder.build_system_prompt(
        scenario=scenario,
        drugs_context=drugs_context,
        dialog_history=dialog_history,
        student_message=pharmacist_text,
        budget_rub=state.patient.budget_rub,
        cart=cart,
    )

    REPLY_SCHEMA = {
        "name": "PatientReply",
        "schema": {
            "type": "object",
            "properties": {
                "reply": {"type": "string"},
                "confidence_delta": {"type": "number"},
                "intent": {"type": "string"},
                "drugs_accepted": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Drug names the patient agreed to buy in this turn",
                },
            },
            "required": ["reply", "confidence_delta", "intent", "drugs_accepted"],
        },
    }

    try:
        raw = await llm_client.complete(
            system_prompt=system_prompt,
            user_prompt=f"Ответь пациентом на реплику фармацевта: «{pharmacist_text}»",
            schema=REPLY_SCHEMA,
        )
        import json as _json
        result = _json.loads(raw) if isinstance(raw, str) else raw
        return result
    except Exception as exc:
        logger.error("Ошибка генерации ответа пациента: %s", exc)
        return {"reply": "Понятно, спасибо.", "confidence_delta": 0.0, "intent": "acknowledge"}


async def _retrieve_drugs_for_turn(query: str) -> List[dict]:
    """Keyword-поиск препаратов по запросу фармацевта через VidalDB."""
    try:
        from database.vidal_db import VidalDB
        db = VidalDB()
        results = db.search(query, limit=5)
        drugs = []
        for r in results:
            full = db.get_drug_full_info(r["id"])
            if full:
                drugs.append(full)
        return drugs
    except Exception as exc:
        logger.warning("RAG retrieval failed: %s", exc)
        return []


def _get_scenario_drug_dicts(scenario: Scenario) -> List[dict]:
    """Возвращает словари препаратов из drug_context сценария через VidalDB."""
    if not scenario.drug_context:
        return []
    try:
        from database.vidal_db import VidalDB
        db = VidalDB()
        drugs = []
        refs = [scenario.drug_context.primary_drug] + scenario.drug_context.alternatives
        for ref in refs:
            if ref.slug.isdigit():
                full = db.get_drug_full_info(int(ref.slug))
                if full:
                    drugs.append(full)
                    continue
            results = db.search(ref.name, limit=1)
            for r in results:
                full = db.get_drug_full_info(r["id"])
                if full:
                    drugs.append(full)
        return drugs
    except Exception as exc:
        logger.warning("Не удалось загрузить препараты сценария: %s", exc)
        return []


def _merge_drug_lists(primary: List[dict], secondary: List[dict]) -> List[dict]:
    """Объединяет два списка препаратов без дублей (по имени)."""
    seen: set = set()
    result = []
    for drug in primary + secondary:
        name = (drug.get("name") or "").lower().strip()
        if name and name not in seen:
            seen.add(name)
            result.append(drug)
    return result


# ---------------------------------------------------------------------------
# Пост-обработка ответа пациента
# ---------------------------------------------------------------------------

_NON_RUSSIAN_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]")
_META_NARRATIVE_RE = re.compile(
    r"студент-фармацевт|фармацевт предложил|пациент:|пациент думает",
    re.IGNORECASE,
)

_FALLBACK_REPLIES: dict[str, str] = {
    "greeting": "Здравствуйте, мне нужна помощь.",
    "symptom_clarification": "Ну, у меня вот эти симптомы. Что посоветуете?",
    "drug_discussion": "Хм, а можно поподробнее об этом лекарстве?",
    "objection": "Я не уверен. Есть что-нибудь подешевле или понадёжнее?",
    "decision": "Ладно, давайте возьму это.",
}
_DEFAULT_FALLBACK = "Понятно. А можете подсказать, сколько это будет стоить?"


def _fallback_reply(active_node: str) -> dict:
    text = _FALLBACK_REPLIES.get(active_node, _DEFAULT_FALLBACK)
    return {"reply": text, "confidence_delta": 0.0, "intent": "acknowledge"}


def _reply_needs_fix(reply_text: str) -> bool:
    return bool(_NON_RUSSIAN_RE.search(reply_text) or _META_NARRATIVE_RE.search(reply_text))


async def _generate_reply(state: LessonSessionState, pharmacist_text: str) -> dict:
    if state.scenario_id:
        return await _process_turn_with_scenario(state, pharmacist_text)
    return await dialogue_simulator.respond(state)


async def _get_sanitized_reply(state: LessonSessionState, pharmacist_text: str) -> dict:
    reply = await _generate_reply(state, pharmacist_text)
    if not _reply_needs_fix(reply.get("reply", "")):
        return reply
    logger.warning("Reply quality issue detected, retrying. node=%s", state.active_node)
    retry = await _generate_reply(state, pharmacist_text)
    if not _reply_needs_fix(retry.get("reply", "")):
        return retry
    logger.warning("Retry also failed, using fallback. node=%s", state.active_node)
    return _fallback_reply(state.active_node)


# Demo helpers
DEMO_SCENARIO = (
    "Тема: ОРВИ → уровень «Практика». Условия задания:\n"
    "Целевой препарат: Кагоцел (остаток 87 дн., план продаж 32 шт.)\n"
    "Комплиментарные товары: Колдакт Флю Плюс, Аквалор протект\n"
    "Задачи: выявить потребность, предложить лечение, закрыть продажу, сделать доп. рекомендацию.\n"
    "Скрытый запрос клиента: Обоснуйте выбор и приоритизируйте нужный бренд."
)
DEMO_DIALOGUE = (
    "Б: Здравствуйте, дайте мне что-нибудь противовирусное.\n"
    "У (распознанный текст): Здравствуйте, давно болеете?\n"
    "Б: Уже третий день.\n"
    "У (распознанный текст): Тогда рекомендую вам взять Кагоцел, его можно применять при запоздалом начале лечения.\n"
    "Б: Хорошо, давайте.\n"
    "У (распознанный текст): Еще какие-то симптомы беспокоят?\n"
    "Б: Да, насморк, температура и головная боль уже замучали.\n"
    "У: Тогда дополнительно рекомендую Колдакт Флю Плюс 1 таб 2 раза в день.\n"
    "Б: Спасибо, давайте всё."
)
DEMO_EVAL = (
    "Оценка практики:\n"
    "- Верность рекомендации: ✅ (вес 40%)\n"
    "- Приоритет продаж: ✅ (вес 35%)\n"
    "- Доп. продажа: ✅ (вес 25%)\n"
    "Итоговый балл: 100 / 100\n\n"
    "✅ Клиенту предложен Кагоцел с аргументацией.\n"
    "✅ Уточнены симптомы, предложен Колдакт Флю Плюс и доп. защита.\n"
    "ℹ Можно дополнительно напомнить про Аквалор протект."
)


def build_demo_payload() -> DrugSelectionInput:
    profile = PatientProfile(
        age=8,
        gender="male",
        pregnancy_status=None,
        chronic_conditions=["аденоиды"],
        liver_impaired=False,
        kidney_impaired=False,
    )
    state = PatientState(
        profile=profile,
        symptoms=["насморк", "повышенная температура", "головная боль"],
        budget_rub=900,
        preference_forms=["суспензия"],
        emotional_state="усталый родитель",
        trust_score=0.4,
    )
    return DrugSelectionInput(
        patient=state,
        topic_id="orvi",
        strategy_id="symptomatic_therapy",
        category="Симптоматическая терапия",
    )
