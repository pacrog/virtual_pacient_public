"""
Конструктор сценариев — Streamlit-страница.

Позволяет выбрать нозологию (МКБ-10), профиль пациента и сгенерировать
один или несколько сценариев через ScenarioFactory + DrugGraph.
"""

import logging
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import List, Optional

_app_dir = str(Path(__file__).parent.parent)
if _app_dir not in sys.path:
    sys.path.insert(0, _app_dir)

import streamlit as st

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Кэшированные ресурсы
# ---------------------------------------------------------------------------

@st.cache_resource
def _get_graph():
    from kg.drug_graph import DrugGraph
    return DrugGraph()


@st.cache_resource
def _get_factory():
    from services.scenario_factory import ScenarioFactory
    return ScenarioFactory()


@st.cache_resource
def _get_storage():
    from services.scenario_storage import ScenarioStorage
    return ScenarioStorage()


@st.cache_data(ttl=3600)
def _load_icd_options() -> List[dict]:
    """Загружает МКБ-10 коды из БД, ограниченные разрешёнными тематическими группами."""
    import sqlite3
    from ui_constants import icd_in_allowed_topics
    db_path = Path(__file__).parent.parent / "database" / "vidal_drugs.db"
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("""
        SELECT dn.icd_code, dn.icd_name, COUNT(DISTINCT dn.drug_id) cnt
        FROM drug_nosologies dn
        GROUP BY dn.icd_code
        ORDER BY dn.icd_code
    """).fetchall()
    conn.close()
    return [
        {"code": r[0], "name": r[1] or r[0], "cnt": r[2]}
        for r in rows
        if icd_in_allowed_topics(r[0])
    ]


def _group_icd_by_parent(icd_options: List[dict]) -> List[dict]:
    """Группирует конкретные коды МКБ по родительскому префиксу.

    J15.0, J15.1, J15.9  ->  группа J15
    J06.9                 ->  группа J06 (один вариант)

    Возвращает список групп, отсортированных по суммарному кол-ву препаратов убыв.
    Каждая группа: {code, name, total_drugs, subcodes, single}
    """
    groups: dict = defaultdict(list)
    for opt in icd_options:
        parent = opt["code"].split(".")[0] if "." in opt["code"] else opt["code"]
        groups[parent].append(opt)

    result = []
    for parent_code, subcodes in groups.items():
        subcodes_sorted = sorted(subcodes, key=lambda x: x["code"])
        total_drugs = sum(s["cnt"] for s in subcodes_sorted)

        # Имя родителя: предпочитаем .9 (неуточненный = наиболее общий в МКБ),
        # затем .0, затем первый по коду
        name = None
        for suffix in (".9", ".0"):
            for sc in subcodes_sorted:
                if sc["code"] == parent_code + suffix:
                    name = sc["name"]
                    break
            if name:
                break
        if not name:
            name = subcodes_sorted[0]["name"]

        result.append({
            "code": parent_code,
            "name": name,
            "total_drugs": total_drugs,
            "subcodes": subcodes_sorted,
            "single": len(subcodes_sorted) == 1,
        })

    result.sort(key=lambda x: x["code"])
    return result


from core.async_utils import run_async


# ---------------------------------------------------------------------------
# Секции UI
# ---------------------------------------------------------------------------

def _section_icd(icd_options: List[dict]) -> Optional[dict]:
    """Шаг 1: выбор нозологии — двухуровневый дропдаун (категория + уточнение)."""
    st.subheader("Шаг 1 — Заболевание")

    groups = _group_icd_by_parent(icd_options)

    search = st.text_input(
        "Поиск по названию",
        placeholder="орви, гипертензия, бронхит...",
        key="icd_search",
    )

    if search:
        s = search.lower()
        # Показываем группу, если совпадает родительский код/имя или любой из подкодов
        filtered_groups = [
            g for g in groups
            if s in g["code"].lower()
            or s in g["name"].lower()
            or any(s in sc["code"].lower() or s in sc["name"].lower() for sc in g["subcodes"])
        ]
    else:
        filtered_groups = groups

    if not filtered_groups:
        st.warning("Ничего не найдено. Попробуйте другой запрос.")
        return None

    # --- Первый дропдаун: родительская категория ---
    def _parent_label(g: dict) -> str:
        if g["single"]:
            return f"{g['name']}  ({g['total_drugs']} препаратов)"
        return f"{g['name']}  ({len(g['subcodes'])} варианта · {g['total_drugs']} препаратов)"

    parent_idx = st.selectbox(
        "Заболевание",
        range(len(filtered_groups)),
        format_func=lambda i: _parent_label(filtered_groups[i]),
        key="icd_parent_select",
    )
    selected_group = filtered_groups[parent_idx]

    # Если уточнение одно — возвращаем сразу, второй дропдаун не нужен
    if selected_group["single"]:
        sc = selected_group["subcodes"][0]
        return {**sc, "is_all": False, "subcodes": [sc]}

    # --- Второй дропдаун: уточнение ---
    # Индекс 0 = "Все уточнения" (берём из всего пула подкодов)
    ALL_IDX = 0
    sub_options = selected_group["subcodes"]
    total_drugs = selected_group["total_drugs"]
    sub_labels = [f"[Все варианты]  ({total_drugs} препаратов суммарно)"] + [
        f"{sc['name']}  ({sc['cnt']} препаратов)"
        for sc in sub_options
    ]
    sub_idx = st.selectbox(
        "Уточнение",
        range(len(sub_labels)),
        format_func=lambda i: sub_labels[i],
        index=ALL_IDX,
        key="icd_sub_select",
    )

    if sub_idx == ALL_IDX:
        st.caption(
            f"При генерации вариант выбирается случайно из {len(sub_options)} уточнений"
        )
        return {
            "code": selected_group["code"],
            "name": selected_group["name"],
            "cnt": total_drugs,
            "is_all": True,
            "subcodes": sub_options,
        }

    sc = sub_options[sub_idx - 1]
    return {**sc, "is_all": False, "subcodes": [sc]}


DIFFICULTY_DESCRIPTIONS = {
    "beginner": "Пациент с одним явным симптомом, без хронических заболеваний и аллергий. Оптимально для первого знакомства с консультированием.",
    "intermediate": "Пациент с несколькими симптомами, возможны хронические заболевания или аллергии. Требует уточняющих вопросов.",
    "advanced": "Пациент с комплексной клинической картиной, сопутствующими заболеваниями и противопоказаниями. Высокий риск ошибки.",
}

PERSONALITY_LABELS = {
    "neutral": "Нейтральный",
    "distrustful": "Недоверчивый",
    "impatient": "Нетерпеливый",
    "overanxious": "Тревожный",
    "overly_positive": "Оптимист",
    "verbose": "Многословный",
}


def _section_patient() -> dict:
    """Шаг 2: профиль пациента."""
    st.subheader("Шаг 2 — Профиль пациента")

    col1, col2 = st.columns(2)
    with col1:
        difficulty = st.selectbox(
            "Сложность сценария",
            ["beginner", "intermediate", "advanced"],
            format_func=lambda x: {"beginner": "Начальный", "intermediate": "Средний", "advanced": "Сложный"}[x],
            key="difficulty",
        )
        st.caption(DIFFICULTY_DESCRIPTIONS[difficulty])
    with col2:
        n_scenarios = st.number_input("Количество сценариев", min_value=1, max_value=10, value=1, key="n_scenarios")

    _PERSONA_OPTIONS = [None, "random"] + list(PERSONALITY_LABELS.keys())
    _PERSONA_DISPLAY = {
        None: "Не выбрано (случайный при генерации)",
        "random": "Случайный",
        **PERSONALITY_LABELS,
    }

    personality_val = st.selectbox(
        "Характер пациента",
        options=_PERSONA_OPTIONS,
        format_func=lambda x: _PERSONA_DISPLAY[x],
        index=0,
        key="persona_personality",
    )

    from models.scenario import PersonaAxes, PersonalityType
    if personality_val in (None, "random"):
        chosen = PersonalityType(random.choice(list(PERSONALITY_LABELS.keys())))
        st.session_state["selected_persona"] = PersonaAxes(personality=chosen)
        if personality_val == "random":
            st.caption(f"Случайно: {PERSONALITY_LABELS[chosen.value]}")
    else:
        st.session_state["selected_persona"] = PersonaAxes(personality=PersonalityType(personality_val))

    return {
        "difficulty": difficulty,
        "n_scenarios": int(n_scenarios),
        "pregnant": False,
        "lactating": False,
        "liver": False,
        "kidney": False,
        "is_child": False,
        "otc_only": False,
    }


def _section_preview(icd: dict, profile: dict):
    """Шаг 3: топ препаратов из пула (тот же алгоритм, что при генерации)."""
    st.subheader("Шаг 3 — Топ препаратов")

    from kg.drug_graph import PatientProfile as KGProfile
    from services.scenario_factory import _dedupe_by_molecule

    kg_profile = KGProfile(
        pregnant=profile["pregnant"],
        lactating=profile["lactating"],
        liver_impairment=profile["liver"],
        kidney_impairment=profile["kidney"],
        is_child=profile["is_child"],
        otc_only=profile["otc_only"],
    )

    graph = _get_graph()
    factory = _get_factory()

    # Собираем кандидатов — по одному или всем подкодам
    subcodes = icd.get("subcodes") or [icd]
    all_candidates = []
    seen_ids: set = set()
    for sc in subcodes:
        for d in graph.get_indicated_drugs(sc["code"], kg_profile, limit=60):
            if d.id not in seen_ids:
                seen_ids.add(d.id)
                all_candidates.append(d)

    pool = _dedupe_by_molecule(all_candidates, 10)

    summary = graph.summary(all_candidates)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Препаратов в пуле", summary["total"])
    c2.metric("Уникальных МНН", summary["unique_molecules"])
    c3.metric("ATX-групп (L3)", summary["atc_classes_l3"])
    c4.metric("Безрецептурных", summary["otc"])

    if not pool:
        st.error("Для данной нозологии с выбранными ограничениями препаратов нет.")
        return None, None

    rows = []
    for d in pool:
        flags = []
        if d.pregnancy_status == "contraindicated":
            flags.append("КИ-беременность")
        if d.children_status == "contraindicated":
            flags.append("КИ-дети")
        if d.liver_status == "contraindicated":
            flags.append("КИ-печень")
        if d.kidney_status == "contraindicated":
            flags.append("КИ-почки")
        rows.append({
            "Препарат": d.name,
            "МНН": d.molecule or "—",
            "АТХ": d.atc_code or "—",
            "Рецепт": "да" if d.prescription_status and "по рецепту" in (d.prescription_status or "") else "нет",
            "Ограничения": ", ".join(flags) if flags else "нет",
        })

    st.caption(f"Топ {len(pool)} препаратов по уникальным МНН — именно из этого пула генерируется сценарий")
    st.dataframe(rows, use_container_width=True, hide_index=True)
    return pool, kg_profile


def _section_generate(icd: dict, profile: dict, kg_profile):
    """Шаг 4: генерация."""
    st.subheader("Шаг 4 — Генерация")

    if st.button("Сгенерировать сценарии", type="primary", key="btn_generate"):
        from models.scenario import DifficultyLevel

        difficulty = DifficultyLevel(profile["difficulty"])
        factory = _get_factory()

        progress = st.progress(0, text="Генерация...")
        results = []
        errors = []

        subcodes = icd.get("subcodes") or [icd]
        is_all = icd.get("is_all", False)

        for i in range(profile["n_scenarios"]):
            progress.progress((i) / profile["n_scenarios"], text=f"Генерация {i+1}/{profile['n_scenarios']}...")
            try:
                chosen_sc = random.choice(subcodes) if is_all else subcodes[0]
                result = run_async(factory.generate(
                    n_scenarios=1,
                    difficulty=difficulty,
                    icd_code=chosen_sc["code"],
                    icd_name=chosen_sc["name"],
                    kg_profile=kg_profile,
                ))
                if result["generated"]:
                    results.extend(result["ids"])
                else:
                    detail = result.get("last_error") or "пул препаратов пуст или LLM вернул невалидный ответ"
                    errors.append(f"Сценарий {i+1}: {detail}")
            except Exception as e:
                logger.error("Ошибка генерации сценария %d: %s", i + 1, e, exc_info=True)
                errors.append(f"Сценарий {i+1}: {e}")

        progress.progress(1.0, text="Готово")

        if results:
            st.success(f"Сгенерировано: {len(results)} сценариев")
            st.session_state["last_generated_ids"] = results

        if errors:
            for err in errors:
                st.error(err)


from ui_constants import DIFFICULTY_LABELS, ICD_CHAPTERS

DIFF_LABELS = {"Все": "Все", **DIFFICULTY_LABELS}


def _section_library():
    """Шаг 5: библиотека сохранённых сценариев, сгруппированных по нозологии."""
    st.subheader("Библиотека сценариев")

    storage = _get_storage()
    topics = storage.list_topics()

    if not topics:
        st.info("Сценариев пока нет. Сгенерируйте первый выше.")
        return

    diff_filter = st.selectbox(
        "Сложность",
        list(DIFF_LABELS.keys()),
        format_func=lambda x: DIFF_LABELS[x],
        key="lib_diff",
    )

    # Группируем темы по главе МКБ (первая буква кода)
    chapter_groups: dict = defaultdict(list)
    for topic in sorted(topics):
        chapter = topic[0].upper() if topic else "?"
        chapter_groups[chapter].append(topic)

    last_ids = st.session_state.get("last_generated_ids", [])
    total_shown = 0

    HIDDEN_CHAPTERS = {"O", "R"}
    for chapter in sorted(chapter_groups.keys()):
        if chapter in HIDDEN_CHAPTERS:
            continue
        chapter_name = ICD_CHAPTERS.get(chapter, f"Группа {chapter}")
        chapter_topics = chapter_groups[chapter]

        # Собираем все сценарии главы с учётом фильтра сложности
        chapter_scenarios = []
        for t in chapter_topics:
            for s in storage.list_by_topic(t):
                if diff_filter == "Все" or s.difficulty == diff_filter:
                    chapter_scenarios.append(s)

        if not chapter_scenarios:
            continue

        total_shown += len(chapter_scenarios)
        st.markdown(f"### {chapter_name}")
        st.caption(f"{len(chapter_scenarios)} сценариев")

        for s in chapter_scenarios:
            is_new = s.id in last_ids
            label = f"[NEW] {s.title}" if is_new else s.title
            with st.expander(f"{label}  |  {DIFF_LABELS.get(s.difficulty, s.difficulty)}  |  {s.created_at[:10]}", expanded=is_new):
                scenario = storage.get(s.id)
                if scenario:
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown(f"**Диагноз:** {scenario.medical_profile.diagnosis}")
                        st.markdown(f"**Нозология:** {scenario.drug_context.topic if scenario.drug_context else '—'}")
                        st.markdown(f"**Симптомы:** {', '.join(scenario.medical_profile.main_symptoms[:4])}")
                        if scenario.medical_profile.medical_history.allergies:
                            st.markdown(f"**Аллергии:** {', '.join(scenario.medical_profile.medical_history.allergies)}")
                        if scenario.medical_profile.medical_history.chronic_conditions:
                            st.markdown(f"**Хроника:** {', '.join(scenario.medical_profile.medical_history.chronic_conditions)}")
                    with c2:
                        if scenario.drug_context:
                            st.markdown(f"**Основной препарат:** {scenario.drug_context.primary_drug.name}")
                            if scenario.drug_context.alternatives:
                                alts = ", ".join(a.name for a in scenario.drug_context.alternatives[:3])
                                st.markdown(f"**Альтернативы:** {alts}")
                            if scenario.drug_context.contraindicated:
                                st.markdown(f"**Противопоказаны:** {', '.join(scenario.drug_context.contraindicated[:3])}")
                        meta = scenario.educational_metadata
                        st.markdown(f"**Цели обучения:** {', '.join(meta.learning_objectives[:2])}")

                    col_json, col_del, _ = st.columns([1, 1, 3])
                    with col_json:
                        import json
                        st.download_button(
                            "JSON",
                            data=json.dumps(scenario.model_dump(mode="json"), ensure_ascii=False, indent=2),
                            file_name=f"{s.id}.json",
                            mime="application/json",
                            key=f"dl_{s.id}",
                        )
                    with col_del:
                        if st.button("Удалить", key=f"del_{s.id}"):
                            storage.delete(s.id)
                            st.rerun()

    if total_shown == 0:
        st.info("Нет сценариев по выбранным фильтрам.")
    else:
        st.caption(f"Всего: {total_shown}")


# ---------------------------------------------------------------------------
# Точка входа
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="Конструктор сценариев", layout="wide")

    if not st.session_state.get("authenticated"):
        st.warning("Необходимо войти в систему. Перейдите на главную страницу.")
        st.stop()

    st.title("Конструктор сценариев")
    st.caption("Детерминированный подбор препаратов по МКБ-10 + генерация нарратива через LLM")

    icd_options = _load_icd_options()

    with st.container():
        icd = _section_icd(icd_options)

    if icd is None:
        return

    st.divider()
    profile = _section_patient()

    st.divider()
    pool, kg_profile = _section_preview(icd, profile)

    if pool:
        st.divider()
        _section_generate(icd, profile, kg_profile)

    st.divider()
    _section_library()


main()
