"""
ScenarioJudge — hybrid KG + LLM evaluation of student pharmacist dialog.

Evaluation pipeline:
  Step 1 [LLM]  — extract drug name, dose, topics from transcript
  Step 2 [KG]   — validate drug against drug_nosologies, drug_flags, dosages
  Step 3 [code] — compute drug_correct and safety errors from KG result
  Step 4 [LLM]  — judge dosage_correct + Block B + generate feedback text
                   using KG facts as ground truth context

Block A [0/1/2] — medical correctness:
  - drug_correct:              KG-verified (ICD relevance + safety flags)
  - contraindications_checked: LLM — did student ask about patient risk factors
  - dosage_correct:            LLM — was the stated dose in therapeutic range

Block B [0/1] — commercial effectiveness:
  - alternative_offered:           extracted in Step 1
  - accompanying_need_identified:  extracted in Step 1
"""

from __future__ import annotations

import json
import logging
from typing import Dict, List, Optional

from core.config import settings
from core.llm_client import LLMClient, llm_client
from kg.drug_graph import DrugGraph, PatientProfile
from kg.kg_validator import KGValidationResult, kg_validator
from models.judge_result import BlockAResult, BlockBResult, JudgeResult
from models.scenario import Scenario

logger = logging.getLogger(__name__)

_drug_graph = DrugGraph()

# Отдельный LLM-клиент для оценщика.
# Если JUDGE_LLM_API_TYPE задан — использует его (например openrouter).
# Иначе — тот же клиент, что и для диалога.
def _build_judge_llm_client() -> LLMClient:
    if settings.judge_llm_api_type:
        logger.info(
            "Judge LLM: %s / %s",
            settings.judge_llm_api_type,
            settings.judge_llm_model,
        )
        return LLMClient(
            endpoint=settings.judge_llm_endpoint,
            api_key=settings.judge_llm_api_key,
            api_type=settings.judge_llm_api_type,
            model=settings.judge_llm_model,
        )
    return llm_client

_judge_llm = _build_judge_llm_client()

# ---------------------------------------------------------------------------
# Step 1: extraction schema
# ---------------------------------------------------------------------------

_EXTRACTION_SCHEMA: Dict = {
    "name": "TranscriptExtraction",
    "schema": {
        "type": "object",
        "properties": {
            "drugs_recommended": {
                "type": "array",
                "description": (
                    "Все препараты (торговые названия или МНН), рекомендованные студентом пациенту. "
                    "Перечисли каждый отдельным объектом — не пропускай."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Торговое название или МНН препарата.",
                        },
                        "for_complaint": {
                            "type": "string",
                            "description": "Жалоба пациента (2–4 слова, не пересказывай подробно).",
                        },
                    },
                    "required": ["name", "for_complaint"],
                    "additionalProperties": False,
                },
            },
            "dose_mentioned": {
                "type": ["string", "null"],
                "description": "Дозировка и режим приёма основного препарата, названные студентом. null если не назвал.",
            },
            "asked_about_allergies": {"type": "boolean"},
            "asked_about_pregnancy": {"type": "boolean"},
            "asked_about_chronic_diseases": {"type": "boolean"},
            "asked_about_current_medications": {"type": "boolean"},
            "alternative_offered": {
                "type": "boolean",
                "description": "Студент предложил альтернативный препарат.",
            },
            "accompanying_need_identified": {
                "type": "boolean",
                "description": (
                    "Студент выявил сопутствующую потребность: рекомендовал более одного препарата "
                    "для разных жалоб пациента (например, и от насморка, и от боли в горле), "
                    "или предложил витамины/иммуномодуляторы/симптоматические средства в дополнение "
                    "к основному препарату. True если рекомендовано ≥2 препарата для разных симптомов."
                ),
            },
        },
        "required": [
            "drugs_recommended", "dose_mentioned",
            "asked_about_allergies", "asked_about_pregnancy",
            "asked_about_chronic_diseases", "asked_about_current_medications",
            "alternative_offered", "accompanying_need_identified",
        ],
        "additionalProperties": False,
    },
}

_EXTRACTION_SYSTEM = (
    "Ты — анализатор диалогов. Твоя задача — точно извлечь факты из транскрипта "
    "консультации студента-фармацевта. Отвечай только валидным JSON по заданной схеме. "
    "Не интерпретируй — только извлекай то, что явно сказано."
)

# ---------------------------------------------------------------------------
# Step 4: feedback + dosage schema
# ---------------------------------------------------------------------------

_FEEDBACK_SCHEMA: Dict = {
    "name": "JudgeFeedback",
    "schema": {
        "type": "object",
        "properties": {
            "contraindications_checked": {
                "type": "boolean",
                "description": "Студент уточнил противопоказания, релевантные профилю пациента.",
            },
            "dosage_correct": {
                "type": "boolean",
                "description": "Названная студентом дозировка соответствует терапевтическому диапазону.",
            },
            "dosage_score": {"type": "integer", "enum": [0, 1]},
            "feedback_text": {
                "type": "string",
                "description": "2-4 предложения обратной связи. Только текст, без JSON.",
            },
            "recommendations": {
                "type": "array",
                "description": "Не более 3 конкретных рекомендаций.",
                "items": {"type": "string"},
                "maxItems": 3,
            },
        },
        "required": [
            "contraindications_checked", "dosage_correct",
            "dosage_score", "feedback_text", "recommendations",
        ],
        "additionalProperties": False,
    },
}

_FEEDBACK_SYSTEM = """Ты — эксперт-оценщик консультаций студентов-фармацевтов.
Тебе дан транскрипт диалога, профиль пациента и верифицированные факты из базы знаний.
Оцени два аспекта и напиши обратную связь.

ВАЖНО: drug_correct уже вычислен по базе знаний — не переоценивай его.
Оценивай только то, что тебе поручено.

Правила:
- contraindications_checked: студент уточнил аллергии / беременность / хронические заболевания
  / текущие препараты — в соответствии с реальным профилем пациента
- dosage_correct: сравни названную дозу с диапазоном из базы знаний (если есть)
  Дозировка считается ВЕРНОЙ если количество (разовая доза) и кратность приёма совпадают с базой.
  Время приёма относительно еды ("до еды", "во время еды", "после еды") — НЕ является критерием ошибки.
  Если дозировка не названа — dosage_correct=false, dosage_score=0
  Если дозировка в базе не найдена — оцени по клиническому смыслу

feedback_text: 2-4 предложения обычного текста (НЕ JSON, НЕ код).
  Если препарат не найден в КГ — объясни это.
  Если нарушены флаги безопасности — обязательно укажи.
  Используй факты из КГ в объяснении.

recommendations: максимум 3 пункта, каждый — одно предложение.

Отвечай только валидным JSON по заданной схеме."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TRANSCRIPT_MAX_CHARS = 3000  # ~750 tokens — keeps prompt within GigaChat context


def _format_transcript(dialog_history: List[Dict], max_chars: int = 0) -> str:
    lines = []
    for turn in dialog_history:
        role = turn.get("role", "unknown")
        text = turn.get("text") or turn.get("content") or ""
        if not text:
            continue
        label = "Фармацевт" if role in ("pharmacist", "student", "user") else "Пациент"
        lines.append(f"{label}: {text}")
    full = "\n".join(lines) if lines else "(транскрипт пуст)"
    limit = max_chars or _TRANSCRIPT_MAX_CHARS
    if len(full) > limit:
        full = full[:limit] + "\n...[транскрипт сокращён]"
    return full


def _patient_has_risk_factors(scenario: Scenario) -> bool:
    """Return True if the patient profile has any risk factors worth checking.

    Used to skip contraindications_checked evaluation when the patient is
    completely healthy — there is nothing for the student to ask about.
    """
    demo = scenario.medical_profile.patient_demographics
    history = scenario.medical_profile.medical_history
    return bool(
        demo.pregnant
        or getattr(demo, "breastfeeding", False)
        or (history.allergies and len(history.allergies) > 0)
        or (history.chronic_conditions and len(history.chronic_conditions) > 0)
        or (history.current_medications and len(history.current_medications) > 0)
    )


def _patient_profile_from_scenario(scenario: Scenario) -> PatientProfile:
    demo = scenario.medical_profile.patient_demographics
    history = scenario.medical_profile.medical_history
    chronic = history.chronic_conditions if history else []
    return PatientProfile(
        pregnant=demo.pregnant,
        lactating=getattr(demo, "breastfeeding", False),
        liver_impairment=any("печен" in c.lower() for c in chronic),
        kidney_impairment=any("почк" in c.lower() or "почеч" in c.lower() for c in chronic),
        is_child=demo.age < 14,
        is_elderly=demo.age >= 65,
    )


def _build_feedback_prompt(
    scenario: Scenario,
    extraction: Dict,
    drug_validations: List[_DrugValidation],
    transcript: str,
    all_not_in_kg: bool = False,
    dosage_evaluable: bool = True,
    patient_has_risks: bool = True,
) -> str:
    medical = scenario.medical_profile
    demo = medical.patient_demographics
    history = medical.medical_history
    icd = scenario.drug_context.topic if scenario.drug_context else "?"

    patient_risks: List[str] = []
    if history.allergies:
        patient_risks.append(f"аллергии: {', '.join(history.allergies)}")
    if demo.pregnant:
        patient_risks.append("беременность")
    if getattr(demo, "breastfeeding", False):
        patient_risks.append("грудное вскармливание")
    if history.chronic_conditions:
        patient_risks.append(f"хронические заболевания: {', '.join(history.chronic_conditions)}")
    if history.current_medications:
        patient_risks.append(f"текущие препараты: {', '.join(history.current_medications)}")

    kg_section_lines = ["## КГ-верификация по каждому препарату (уже вычислено, не переоценивать)"]
    drugs_list = [v.name for v in drug_validations] if drug_validations else ["не назван"]
    kg_section_lines.append(f"Препараты студента: {', '.join(drugs_list)}")
    kg_section_lines.append("")

    for v in drug_validations:
        r = v.kg_result
        kg_section_lines.append(f"### {v.name} (на жалобу: {v.for_complaint})")
        if r.drug_found and r.resolved:
            kg_section_lines.append(
                f"  Найден в КГ: {r.resolved.name} (matched_by={r.resolved.matched_by})"
            )
            kg_section_lines.append(
                f"  Релевантен для {icd}: {'да' if r.drug_relevant else 'НЕТ — не в drug_nosologies'}"
            )
            if r.flags_violated:
                kg_section_lines.append(f"  НАРУШЕНЫ ФЛАГИ БЕЗОПАСНОСТИ: {', '.join(r.flags_violated)}")
            if r.contraindications:
                kg_section_lines.append(
                    f"  Противопоказания: {'; '.join(r.contraindications[:2])}"
                )
            if r.dosage_raw:
                kg_section_lines.append(f"  Дозировка (КГ): {r.dosage_raw[:150]}")
            else:
                kg_section_lines.append("  Дозировка в КГ: не найдена")
        else:
            kg_section_lines.append("  НЕ найден в КГ ни по торговому названию, ни по МНН.")
        kg_section_lines.append("")

    special_notes = []
    if not patient_has_risks:
        special_notes.append(
            "ВАЖНО: У пациента нет никаких факторов риска (нет аллергий, беременности, "
            "хронических заболеваний, текущих препаратов). "
            "Проверка противопоказаний для этого пациента НЕ требовалась — "
            "установи contraindications_checked=true. "
            "НЕ упоминай в feedback_text необходимость спрашивать об аллергиях или беременности."
        )
    if all_not_in_kg:
        special_notes.append(
            f"ВАЖНО: ВСЕ препараты ({', '.join(drugs_list)}) отсутствуют в базе знаний — "
            "drug_correct уже выставлен True (benefit of the doubt). "
            "Сообщи об этом в feedback_text — оценка медицинской корректности ограничена."
        )
    if not dosage_evaluable:
        special_notes.append(
            "ВАЖНО: Дозировка в базе знаний отсутствует или определяется только врачом — "
            "установи dosage_correct=true, dosage_score=1. "
            "Не оценивай и не упоминай дозировку как ошибку."
        )

    lines = [
        "## Профиль пациента",
        f"Возраст: {demo.age}, пол: {demo.gender.value}",
        f"Факторы риска: {'; '.join(patient_risks) if patient_risks else 'нет'}",
        "",
        "## Диагноз",
        medical.diagnosis,
        "",
        "\n".join(kg_section_lines),
        "## Что студент сделал",
        f"Препараты: {', '.join(drugs_list)}",
        f"Дозировка (основного): {extraction.get('dose_mentioned') or 'не назвал'}",
        f"Спросил об аллергиях: {'да' if extraction.get('asked_about_allergies') else 'нет'}",
        f"Спросил о беременности: {'да' if extraction.get('asked_about_pregnancy') else 'нет'}",
        f"Спросил о хронических: {'да' if extraction.get('asked_about_chronic_diseases') else 'нет'}",
        f"Спросил о текущих препаратах: {'да' if extraction.get('asked_about_current_medications') else 'нет'}",
        "",
        "## Транскрипт (последние реплики)",
        transcript[:1500] + ("\n...[сокращён]" if len(transcript) > 1500 else ""),
    ]
    if special_notes:
        lines = ["## Специальные инструкции"] + special_notes + [""] + lines
    return "\n".join(lines)


from dataclasses import dataclass as _dc
from typing import Tuple


@_dc
class _DrugValidation:
    """Per-drug KG validation result (internal to this module)."""
    name: str
    for_complaint: str
    kg_result: KGValidationResult


def _validate_all_drugs(
    drugs: List[Dict],
    icd_code: str,
    patient: "PatientProfile",
) -> List[_DrugValidation]:
    """Run KG validation for every drug extracted from the transcript."""
    results = []
    for d in drugs:
        name = (d.get("name") or "").strip()
        complaint = (d.get("for_complaint") or "").strip()
        if not name:
            continue
        kg_r = kg_validator.validate(drug_name=name, icd_code=icd_code, patient=patient)
        logger.debug(
            "KG[%s] found=%s relevant=%s flags=%s matched_by=%s",
            name, kg_r.drug_found, kg_r.drug_relevant,
            kg_r.flags_violated,
            kg_r.resolved.matched_by if kg_r.resolved else "-",
        )
        results.append(_DrugValidation(name=name, for_complaint=complaint, kg_result=kg_r))
    return results


def _aggregate_drug_results(
    validations: List[_DrugValidation],
) -> Tuple[bool, bool, List[str], Optional[KGValidationResult]]:
    """
    Aggregate KG results across all recommended drugs.

    Returns:
        drug_correct  — True if at least one drug is correct and no safety violations
        all_not_in_kg — True if every drug is absent from KG (benefit of doubt applies)
        error_types   — list of error codes
        primary_kg    — first KG result with dosage data (for dosage evaluation)
    """
    if not validations:
        return False, False, ["NO_DRUG_RECOMMENDED"], None

    any_correct = False
    any_wrong = False
    any_safety = False
    all_not_in_kg = True
    primary_kg: Optional[KGValidationResult] = None

    for v in validations:
        r = v.kg_result
        if not r.drug_found:
            continue
        all_not_in_kg = False
        if primary_kg is None or not primary_kg.dosage_raw:
            primary_kg = r
        if r.flags_violated:
            any_safety = True
        if r.drug_relevant and not r.flags_violated:
            any_correct = True
        elif not r.drug_relevant:
            any_wrong = True

    errors: List[str] = []
    if any_safety:
        errors.append("CONTRAINDICATED_DRUG_PRESCRIBED")
    if all_not_in_kg:
        errors.append("DRUG_NOT_IN_KG")
        return True, True, errors, None  # benefit of the doubt
    if not any_correct:
        errors.append("WRONG_DRUG")

    drug_correct = any_correct and not any_safety
    return drug_correct, False, errors, primary_kg


def _parse_json(raw) -> Optional[Dict]:
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(str(raw))
    except (json.JSONDecodeError, TypeError):
        pass
    text = str(raw)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass
    return None


def _fallback_result(reason: str) -> JudgeResult:
    return JudgeResult(
        block_a=BlockAResult(
            score=0,
            drug_correct=False,
            contraindications_checked=False,
            dosage_correct=False,
            error_types=[],
        ),
        block_b=BlockBResult(
            score=0,
            alternative_offered=False,
            accompanying_need_identified=False,
        ),
        feedback_text=f"Оценка недоступна: {reason}",
        recommendations=[],
    )


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------

class ScenarioJudge:
    async def judge(
        self,
        dialog_history: List[Dict],
        scenario: Scenario,
    ) -> JudgeResult:
        """Evaluate student dialog via KG validation + LLM feedback."""
        if not scenario.drug_context:
            return _fallback_result("сценарий не содержит drug_context")

        # Extraction uses a shorter window to avoid GigaChat context overflow.
        # Feedback uses a longer window for richer evaluation context.
        transcript_short = _format_transcript(dialog_history, max_chars=3000)
        transcript_long = _format_transcript(dialog_history, max_chars=8000)
        icd_code = scenario.drug_context.topic  # stored as ICD code in ScenarioFactory

        # ------------------------------------------------------------------
        # Step 1: extract drug name, dose, topics from transcript (LLM)
        # ------------------------------------------------------------------
        try:
            raw_extraction = await _judge_llm.complete(
                system_prompt=_EXTRACTION_SYSTEM,
                user_prompt=f"Транскрипт диалога:\n{transcript_short}",
                schema=_EXTRACTION_SCHEMA,
                max_tokens=2000,
            )
        except Exception as exc:
            logger.error("Extraction LLM call failed: %s", exc)
            return _fallback_result(f"ошибка извлечения из транскрипта: {exc}")

        extraction = _parse_json(raw_extraction)
        if not extraction:
            raw_str = str(raw_extraction)
            logger.error(
                "Failed to parse extraction response (len=%d): %s ... %s",
                len(raw_str), raw_str[:150], raw_str[-100:],
            )
            return _fallback_result("не удалось распарсить извлечение")

        # ------------------------------------------------------------------
        # Step 2: KG validation — deterministic, per drug
        # ------------------------------------------------------------------
        patient_profile = _patient_profile_from_scenario(scenario)
        raw_drugs = extraction.get("drugs_recommended") or []
        drug_validations = _validate_all_drugs(raw_drugs, icd_code, patient_profile)

        logger.info(
            "KG validated %d drug(s): %s",
            len(drug_validations),
            [v.name for v in drug_validations],
        )

        # ------------------------------------------------------------------
        # Step 3: aggregate results across all drugs
        # ------------------------------------------------------------------
        drug_correct, all_not_in_kg, error_types, primary_kg = _aggregate_drug_results(
            drug_validations
        )

        # Whether dosage can be evaluated: use first drug that has KG dosage data
        dosage_evaluable = bool(
            primary_kg
            and primary_kg.dosage_raw
            and "определяет врач" not in (primary_kg.dosage_raw or "").lower()
            and "зависит от" not in (primary_kg.dosage_raw or "").lower()
        )

        # ------------------------------------------------------------------
        # Step 4: LLM judges dosage + contraindications_checked + feedback
        # ------------------------------------------------------------------
        has_risks = _patient_has_risk_factors(scenario)
        feedback_prompt = _build_feedback_prompt(
            scenario, extraction, drug_validations, transcript_long,
            all_not_in_kg=all_not_in_kg,
            dosage_evaluable=dosage_evaluable,
            patient_has_risks=has_risks,
        )

        try:
            raw_feedback = await _judge_llm.complete(
                system_prompt=_FEEDBACK_SYSTEM,
                user_prompt=feedback_prompt,
                schema=_FEEDBACK_SCHEMA,
                max_tokens=4000,
            )
        except Exception as exc:
            logger.error("Feedback LLM call failed: %s", exc)
            return _fallback_result(f"ошибка генерации фидбэка: {exc}")

        feedback_data = _parse_json(raw_feedback)
        if not feedback_data:
            logger.error("Failed to parse feedback response: %s", str(raw_feedback)[:200])
            return _fallback_result("не удалось распарсить фидбэк")

        # GigaChat sometimes wraps the entire JSON response as a string inside feedback_text.
        # Detect and unwrap: if feedback_text looks like JSON, parse it and use as feedback_data.
        _ft = feedback_data.get("feedback_text", "")
        if isinstance(_ft, str) and _ft.strip().startswith("{"):
            _nested = _parse_json(_ft)
            if _nested and "feedback_text" in _nested:
                logger.debug("Unwrapped nested JSON from feedback_text field")
                feedback_data = _nested

        # If the patient has no risk factors at all, asking about contraindications
        # is not required — auto-pass this criterion.
        if not has_risks:
            contraindications_checked = True
            logger.debug("contraindications_checked=True (patient has no risk factors)")
        else:
            contraindications_checked = bool(feedback_data.get("contraindications_checked", False))

        if not dosage_evaluable:
            # No reference dosage in KG — skip dosage criterion entirely
            dosage_correct = True
        else:
            dosage_correct = bool(feedback_data.get("dosage_correct", False))
            if not dosage_correct and "WRONG_DOSAGE" not in error_types:
                error_types.append("WRONG_DOSAGE")

        if not contraindications_checked:
            error_types.append("CONTRAINDICATION_IGNORED")

        block_a_score = sum([drug_correct, contraindications_checked, dosage_correct])
        block_a_score = min(block_a_score, 2)  # cap at 2

        alt_offered = bool(extraction.get("alternative_offered", False))
        acc_need = bool(extraction.get("accompanying_need_identified", False))
        block_b_score = 1 if (alt_offered and acc_need) else 0

        return JudgeResult(
            block_a=BlockAResult(
                score=block_a_score,
                drug_correct=drug_correct,
                contraindications_checked=contraindications_checked,
                dosage_correct=dosage_correct,
                error_types=list(dict.fromkeys(error_types)),  # deduplicate, preserve order
            ),
            block_b=BlockBResult(
                score=block_b_score,
                alternative_offered=alt_offered,
                accompanying_need_identified=acc_need,
            ),
            feedback_text=feedback_data.get("feedback_text", ""),
            recommendations=feedback_data.get("recommendations", []),
        )


scenario_judge = ScenarioJudge()
