from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from services.repository import DrugRecord, repository
from models.schemas import DrugSelectionInput, PatientState


def _match_indications(drug: DrugRecord, symptoms: List[str]) -> bool:
    normalized_symptoms = {sym.lower() for sym in symptoms}
    normalized_indications = {ind.lower() for ind in drug.indications}
    return bool(normalized_symptoms & normalized_indications)


def _has_contraindication(drug: DrugRecord, patient: PatientState) -> bool:
    flags = drug.flags
    if patient.profile.pregnancy_status and "pregnancy" in flags:
        return "противопоказ" in flags["pregnancy"].lower()
    if patient.profile.liver_impaired and "liver" in flags:
        return "противопоказ" in flags["liver"].lower()
    if patient.profile.kidney_impaired and "kidney" in flags:
        return "противопоказ" in flags["kidney"].lower()
    if patient.profile.age < 12 and "children" in flags:
        text = flags["children"].lower()
        if "нельзя" in text or "противопоказ" in text:
            return True
    return False


def _priority_score(drug: DrugRecord) -> float:
    expiry_component = 1.0 - min(drug.expiry_days_left, 365) / 365
    plan_component = min(drug.sales_plan_units, 200) / 200
    return round(0.6 * expiry_component + 0.4 * plan_component, 4)


@dataclass
class DrugSelector:
    async def select(self, payload: DrugSelectionInput) -> Tuple[DrugRecord, List[DrugRecord]]:
        candidates = await repository.fetch_drugs_by_category(payload.category)
        scored: List[Tuple[float, DrugRecord]] = []
        fallback: List[Tuple[float, DrugRecord]] = []
        for drug in candidates:
            if _has_contraindication(drug, payload.patient):
                continue
            score = _priority_score(drug)
            if _match_indications(drug, payload.patient.symptoms):
                scored.append((score, drug))
            else:
                fallback.append((score * 0.8, drug))

        scored.sort(key=lambda item: item[0], reverse=True)
        fallback.sort(key=lambda item: item[0], reverse=True)

        pool = scored or fallback
        if not pool:
            raise ValueError("No suitable drug found for scenario")
        top_drug = pool[0][1]
        complementary = await repository.fetch_drugs_by_slugs(top_drug.complementary_slugs)
        return top_drug, complementary


drug_selector = DrugSelector()
