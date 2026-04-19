"""
Streamlit UI для виртуального пациента.

Запуск:
    streamlit run streamlit_app.py

Дополнительные страницы (pages/) подхватываются автоматически:
    - pages/scenario_constructor.py  — конструктор сценариев
    - pages/kg_stats.py              — статистика графа знаний
"""

import logging
import logging.handlers
import sys
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

# Гарантируем, что директория приложения всегда в sys.path,
# независимо от того, откуда запущен streamlit.
_app_dir = str(Path(__file__).parent)
if _app_dir not in sys.path:
    sys.path.insert(0, _app_dir)

import streamlit as st

# ctranslate2 MUST be imported before torch to avoid cublas DLL conflict on Windows.
# torch loads its own cublas64_12.dll, which prevents ctranslate2 from loading its copy.
try:
    import ctranslate2  # noqa: F401
except Exception:
    pass

_log_dir = Path(__file__).parent / "logs"
_log_dir.mkdir(exist_ok=True)
_log_file = _log_dir / "app.log"
_activity_log_file = _log_dir / "activity.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.handlers.RotatingFileHandler(
            _log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
        ),
    ],
)
logger = logging.getLogger(__name__)

# Отдельный logger для активности пользователей — пишет в activity.log
_activity_logger = logging.getLogger("activity")
_activity_logger.setLevel(logging.INFO)
_activity_logger.propagate = False  # не дублировать в app.log
if not _activity_logger.handlers:
    _ah = logging.handlers.RotatingFileHandler(
        _activity_log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    _ah.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    _activity_logger.addHandler(_ah)


def log_activity(action: str, **kwargs) -> None:
    """Запись события активности пользователя в activity.log."""
    uid = st.session_state.get("user_id", "?")[:8] if "user_id" in st.session_state else "?"
    pid = st.session_state.get("pharmacist_id", "") or "-"
    parts = [f"[uid={uid}]", f"[pid={pid}]", action]
    for k, v in kwargs.items():
        if isinstance(v, str) and len(v) > 80:
            v = v[:77] + "..."
        parts.append(f"{k}={v!r}")
    _activity_logger.info(" ".join(parts))

MAX_TURNS = 20

from ui_constants import ICD_CHAPTERS


# ===========================================================================
# Инициализация тяжёлых компонентов один раз на процесс
# ===========================================================================

@st.cache_resource
def get_speech_recognizer():
    """Инициализирует распознаватель речи и кэширует его на весь процесс."""
    from core.config import get_settings
    from core.speech_recognition import build_speech_recognizer
    cfg = get_settings()
    recognizer, error = build_speech_recognizer(cfg)
    if error:
        logger.warning("Распознавание речи недоступно: %s", error)
    return recognizer


@st.cache_resource
def get_base_components():
    """Инициализирует компоненты, не зависящие от LLM-провайдера."""
    from core.dialog_completion_detector import DialogCompletionDetector
    from core.session_manager import SessionManager
    from database.dialog_db import DialogDB

    sessions_dir = Path(__file__).parent / "data" / "sessions"
    return SessionManager(sessions_dir=sessions_dir), DialogDB(), DialogCompletionDetector()


@st.cache_resource
def get_llm_client(llm_api_type: str, llm_model: str, ollama_base_url: str):
    """LLMClient для коротких вызовов (intent detection, LLM-as-Judge)."""
    import os
    from dotenv import load_dotenv
    from core.llm_client import LLMClient

    load_dotenv(Path(__file__).parent / ".env")
    api_key = None
    if llm_api_type == "gigachat":
        api_key = os.getenv("GIGACHAT_CLIENT_SECRET")
    elif llm_api_type == "openai":
        api_key = os.getenv("OPENAI_API_KEY")

    return LLMClient(
        api_type=llm_api_type,
        model=llm_model,
        ollama_base_url=ollama_base_url,
        api_key=api_key,
    )


@st.cache_resource
def get_dialog_manager(llm_api_type: str, llm_model: str, ollama_base_url: str):
    """Создаёт DialogManager, кэшированный по параметрам LLM-провайдера."""
    import os
    from dotenv import load_dotenv
    from core.dialog_manager import DialogManager

    load_dotenv(Path(__file__).parent / ".env")
    db_path = str(Path(__file__).parent / "database" / "vidal_drugs.db")

    api_key = None
    if llm_api_type == "gigachat":
        api_key = os.getenv("GIGACHAT_CLIENT_SECRET")
    elif llm_api_type == "openai":
        api_key = os.getenv("OPENAI_API_KEY")

    return DialogManager(
        db_path=db_path,
        llm_api_key=api_key,
        llm_api_type=llm_api_type,
        llm_model=llm_model,
        ollama_base_url=ollama_base_url,
    )


_COMPONENTS_WARMED = False


def _warmup_components(api_type: str, model: str, ollama_base_url: str) -> None:
    """Прогревает все тяжёлые компоненты при первом запуске процесса."""
    global _COMPONENTS_WARMED
    if _COMPONENTS_WARMED:
        return
    with st.spinner("Инициализация компонентов..."):
        get_base_components()
        get_speech_recognizer()
        get_dialog_manager(api_type, model, ollama_base_url)
    _COMPONENTS_WARMED = True


LLM_PROVIDERS = {
    "ollama": "Ollama (локальная)",
    "gigachat": "GigaChat (API)",
}

OLLAMA_MODELS = [
    "qwen2.5:7b",
    "qwen2.5:14b",
    "llama3:8b",
    "mistral:7b",
    "gemma2:9b",
]

GIGACHAT_MODELS = [
    "GigaChat",
    "GigaChat-Pro",
    "GigaChat-Max",
]


def get_components():
    """Собирает все компоненты с учётом выбранного LLM-провайдера."""
    session_mgr, dialog_db, completion_detector = get_base_components()

    llm_cfg = st.session_state.get("llm_config", {})
    llm_api_type = llm_cfg.get("api_type", "ollama")
    llm_model = llm_cfg.get("model", "qwen2.5:7b")
    ollama_base_url = llm_cfg.get("ollama_base_url", "http://localhost:11434")

    dialog_mgr = get_dialog_manager(llm_api_type, llm_model, ollama_base_url)

    return session_mgr, dialog_mgr, dialog_db, completion_detector


# ===========================================================================
# Фабрика сценариев
# ===========================================================================

def _build_scenario_factory():
    """Создаёт ScenarioFactory с LLMClient, настроенным под текущий сайдбар."""
    import os
    from dotenv import load_dotenv
    from core.llm_client import LLMClient
    from services.scenario_factory import ScenarioFactory

    load_dotenv(Path(__file__).parent / ".env")
    db_path = str(Path(__file__).parent / "database" / "vidal_drugs.db")

    llm_cfg = st.session_state.get("llm_config", {})
    api_type = llm_cfg.get("api_type", "ollama")
    model = llm_cfg.get("model", "qwen2.5:7b")
    ollama_base_url = llm_cfg.get("ollama_base_url", "http://localhost:11434")

    api_key = None
    if api_type == "gigachat":
        api_key = os.getenv("GIGACHAT_CLIENT_SECRET")
    elif api_type == "openai":
        api_key = os.getenv("OPENAI_API_KEY")

    llm = LLMClient(
        api_type=api_type,
        model=model,
        ollama_base_url=ollama_base_url,
        api_key=api_key,
    )

    return ScenarioFactory(db_path=db_path, llm=llm)


def _inject_persona(scenario):
    """Инжектирует выбранные PersonaAxes в сценарий."""
    from models.scenario import PersonaAxes
    persona = st.session_state.get("selected_persona", PersonaAxes())
    scenario.behavioral_profile.persona_axes = persona
    return scenario


# ===========================================================================
# Хелперы
# ===========================================================================

from core.async_utils import run_async


def transcribe_audio(audio_bytes: bytes) -> Optional[str]:
    """Транскрибирует WAV-байты через Whisper. Возвращает текст или None."""
    import tempfile
    recognizer = get_speech_recognizer()
    if recognizer is None:
        st.warning("Распознавание речи не настроено (SPEECH_RECOGNIZER=off или whisper не установлен).")
        return None
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(audio_bytes)
        tmp_path = Path(f.name)
    try:
        return run_async(recognizer.transcribe(tmp_path))
    except Exception as exc:
        logger.error("Ошибка транскрипции: %s", exc)
        st.error(f"Не удалось распознать речь: {exc}")
        return None
    finally:
        tmp_path.unlink(missing_ok=True)



def init_session():
    """Инициализирует начальные значения st.session_state."""
    from models.scenario import PersonaAxes
    defaults = {
        "user_id": str(uuid.uuid4()),
        "pharmacist_id": "",         # стабильный ID фармацевта (вводится вручную)
        "page": "select",            # select | dialog | feedback
        "scenario_id": None,
        "scenario_obj": None,         # Scenario (сгенерированный фабрикой)
        "message_count": 0,
        "turn_meta": [],
        "scenario_generated_at": None,
        "messages": [],              # [{"role": "patient"|"pharmacist", "content": str}]
        "eval_result": None,
        "dialog_id": None,
        "feedback_submitted": False,
        "fsm_turn_count": 0,
        "fsm_active_node": "greeting",
        "last_audio_key": 0,         # счётчик для сброса st.audio_input между ходами
        "awaiting_checkout": False,  # ожидание итоговой реплики студента с чеком
        "selected_persona": PersonaAxes(),
        "llm_config": {
            "api_type": "gigachat",
            "model": "GigaChat",
            "ollama_base_url": "http://localhost:11434",
        },
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ===========================================================================
# Страница: выбор сценария
# ===========================================================================

def _render_persona_sidebar():
    """Виджет выбора PersonaAxes в сайдбаре. Сохраняет PersonaAxes в session_state."""
    from models.scenario import (
        PersonaAxes, PersonalityType, LanguageProficiency, RecallLevel, ConfusionLevel,
    )

    PERSONALITY_LABELS = {
        "neutral": "Нейтральный",
        "distrustful": "Недоверчивый",
        "impatient": "Нетерпеливый",
        "overanxious": "Тревожный",
        "overly_positive": "Оптимист",
        "verbose": "Многословный",
    }
    LANGUAGE_LABELS = {
        "basic": "Базовый (A)",
        "intermediate": "Средний (B)",
        "advanced": "Продвинутый (C)",
    }
    RECALL_LABELS = {
        "high": "Хорошая",
        "low": "Слабая",
    }
    CONFUSION_LABELS = {
        "normal": "Норма",
        "high": "Растерян",
    }

    with st.sidebar:
        st.subheader("Тип пациента")

        personality_val = st.selectbox(
            "Характер",
            options=list(PERSONALITY_LABELS.keys()),
            format_func=lambda x: PERSONALITY_LABELS[x],
            key="persona_personality",
        )
        language_val = st.selectbox(
            "Речь",
            options=list(LANGUAGE_LABELS.keys()),
            format_func=lambda x: LANGUAGE_LABELS[x],
            key="persona_language",
        )
        recall_val = st.selectbox(
            "Память на анамнез",
            options=list(RECALL_LABELS.keys()),
            format_func=lambda x: RECALL_LABELS[x],
            key="persona_recall",
        )

        confusion_options = list(CONFUSION_LABELS.keys())
        confusion_disabled = not (
            personality_val == "neutral"
            and language_val == "intermediate"
            and recall_val == "high"
        )
        if confusion_disabled:
            confusion_val = "normal"
            st.caption("Состояние: Норма (растерянность доступна только при нейтральном характере, средней речи и хорошей памяти)")
        else:
            confusion_val = st.selectbox(
                "Состояние",
                options=confusion_options,
                format_func=lambda x: CONFUSION_LABELS[x],
                key="persona_confusion",
            )

        st.session_state["selected_persona"] = PersonaAxes(
            personality=PersonalityType(personality_val),
            language_proficiency=LanguageProficiency(language_val),
            recall_level=RecallLevel(recall_val),
            confusion_level=ConfusionLevel(confusion_val),
        )


def _render_llm_sidebar():
    """Виджет выбора LLM-провайдера в сайдбаре."""
    with st.sidebar:
        st.subheader("LLM-провайдер")

        api_type = st.selectbox(
            "Провайдер",
            options=list(LLM_PROVIDERS.keys()),
            format_func=lambda x: LLM_PROVIDERS[x],
            key="llm_provider_select",
        )

        if api_type == "ollama":
            model = st.selectbox(
                "Модель",
                options=OLLAMA_MODELS,
                key="llm_model_select",
            )
            ollama_url = st.text_input(
                "Ollama URL",
                value="http://localhost:11434",
                key="ollama_url_input",
            )
        else:
            model = st.selectbox(
                "Модель",
                options=GIGACHAT_MODELS,
                key="llm_model_select_gc",
            )
            ollama_url = "http://localhost:11434"

        st.session_state["llm_config"] = {
            "api_type": api_type,
            "model": model,
            "ollama_base_url": ollama_url,
        }

        provider_label = LLM_PROVIDERS[api_type]
        st.caption(f"Текущий: {provider_label} / {model}")
        st.divider()


DIFFICULTY_LABELS_RU = {
    "beginner": "Начальный",
    "intermediate": "Средний",
    "advanced": "Сложный",
}

_RECENT_SCENARIOS_COUNT = 5


def _render_recent_scenarios(storage) -> None:
    """Секция 'Недавно созданные' — показывает N последних сценариев из конструктора."""
    recent = storage.list_recent(_RECENT_SCENARIOS_COUNT)
    if not recent:
        return

    st.subheader("Недавно созданные")
    for row in recent:
        col_title, col_diff, col_btn = st.columns([5, 2, 2])
        icd_label = row.get("icd_name") or row.get("topic", "")
        with col_title:
            st.markdown(f"**{row['title']}**")
            st.caption(icd_label)
        with col_diff:
            diff_label = DIFFICULTY_LABELS_RU.get(row["difficulty"], row["difficulty"])
            st.caption(diff_label)
        with col_btn:
            if st.button("Начать", key=f"recent_{row['id']}"):
                scenario = storage.get(row["id"])
                if scenario:
                    scenario = _inject_persona(scenario)
                    start_scenario(scenario)
                else:
                    st.error("Сценарий не найден в хранилище.")
    st.divider()


def page_select():
    st.title("Виртуальный пациент")
    st.write("Практика фармацевтического консультирования. Выберите тему и уровень сложности:")
    st.divider()

    st.caption(f"Вы вошли как: **{st.session_state.pharmacist_id}**")
    st.divider()

    # Темы — только из БД (icd_name + count уже там)
    from services.scenario_storage import scenario_storage
    from database.dialog_db import DialogDB

    all_topics = scenario_storage.list_topics_with_meta()

    # Прогресс текущего фармацевта
    pharmacist_id = st.session_state.get("pharmacist_id", "")
    played_ids = DialogDB().get_played_scenario_ids(pharmacist_id) if pharmacist_id else set()

    # Строим карточки по разрешённым тематическим группам
    from ui_constants import TOPIC_GROUPS
    topic_cards = []
    for tg in TOPIC_GROUPS:
        icd_codes = [
            t["icd_code"] for t in all_topics
            if any(t["icd_code"].startswith(p) for p in tg["icd_prefixes"])
        ]
        if not icd_codes:
            continue
        all_ids = set(scenario_storage.get_ids_from_topics(icd_codes))
        total = len(all_ids)
        played = len(all_ids & played_ids)
        topic_cards.append({
            "id": tg["id"],
            "name": tg["name"],
            "icd_codes": icd_codes,
            "icd_name": tg["name"],
            "total": total,
            "played": played,
        })

    any_shown = bool(topic_cards)
    cols_per_row = 3
    for i in range(0, len(topic_cards), cols_per_row):
        row = topic_cards[i:i + cols_per_row]
        cols = st.columns(len(row))
        for col, card in zip(cols, row):
            with col:
                all_done = card["played"] >= card["total"] and card["total"] > 0
                progress_str = f"{card['played']}/{card['total']}" + (" — все пройдены" if all_done else "")
                st.caption(progress_str)
                if st.button(card["name"], key=f"btn_topic_{card['id']}", use_container_width=True):
                    generate_and_start(card, played_ids)
    if any_shown:
        st.divider()

    if not any_shown:
        st.info("Сценариев пока нет. Перейдите в конструктор и сгенерируйте первые сценарии.")

    _render_recent_scenarios(scenario_storage)

    st.markdown("**Не нашли нужной группы сценариев?**")
    if st.button("Перейти в конструктор сценариев"):
        st.switch_page("pages/konstruktor_scenariev.py")


def generate_and_start(topic: dict, played_ids: set = None):
    """Загружает готовый сценарий из пула или генерирует новый через ScenarioFactory.
    topic может содержать icd_codes (список) или icd_code (строка)."""
    import random as _random
    from services.scenario_storage import scenario_storage
    from models.scenario import DifficultyLevel

    icd_codes = topic.get("icd_codes") or [topic["icd_code"]]
    icd_code = icd_codes[0]

    # Сложность выбирается случайно — студент её не видит
    diff_enum = _random.choice(list(DifficultyLevel))

    log_activity("topic_selected", topic=topic.get("id", icd_code), icd=icd_code, difficulty=diff_enum.value)

    # Сначала пробуем загрузить готовый сценарий из пула (исключая уже пройденные)
    exclude = list(played_ids) if played_ids else None
    scenario = scenario_storage.get_random_from_topics(icd_codes, exclude_ids=exclude)

    if scenario:
        logger.info("Loaded pre-generated scenario: %s", scenario.scenario_id)
    else:
        # Fallback: генерируем на лету
        factory = _build_scenario_factory()

        with st.spinner(f"Генерация сценария по теме \"{topic.get('title') or topic.get('name', icd_code)}\"..."):
            try:
                result = run_async(factory.generate(
                    n_scenarios=1,
                    difficulty=diff_enum,
                    icd_code=icd_code,
                    icd_name=topic["icd_name"],
                ))
            except Exception as exc:
                logger.error("Ошибка генерации сценария: %s", exc, exc_info=True)
                st.error(f"Не удалось сгенерировать сценарий: {exc}")
                return

        if result["generated"] == 0:
            last_err = result.get("last_error", "неизвестная ошибка")
            st.error(f"Фабрика не смогла создать сценарий ({result['errors']} ошибок). Последняя: {last_err}")
            return

        scenario_id = result["ids"][0]
        scenario = scenario_storage.get(scenario_id)
        if not scenario:
            st.error("Сценарий сгенерирован, но не найден в хранилище.")
            return

    # Инжектируем PersonaAxes
    scenario = _inject_persona(scenario)

    start_scenario(scenario)


def start_scenario(scenario):
    session_mgr, _, _, _ = get_components()

    user_id = st.session_state.user_id
    session_mgr.create_session(user_id=user_id, scenario_id=scenario.scenario_id)

    symptoms = scenario.medical_profile.main_symptoms
    opening = (
        f"Здравствуйте. У меня {', '.join(symptoms[:3])}. Посоветуйте что-нибудь."
        if symptoms else "Здравствуйте, мне нужна помощь."
    )
    session_mgr.add_patient_message(user_id, opening)
    log_activity("dialog_start", scenario=scenario.scenario_id,
                 title=scenario.title, difficulty=scenario.educational_metadata.difficulty_level.value)

    st.session_state.update(
        page="dialog",
        scenario_id=scenario.scenario_id,
        scenario_obj=scenario,
        message_count=0,
        scenario_generated_at=datetime.now().isoformat(),
        turn_meta=[{"role": "patient", "llm_response_ms": 0, "confidence": None,
                    "tokens_used": None, "retrieved_drugs_count": 0, "model": None,
                    "fsm_phase": "greeting"}],
        messages=[{"role": "patient", "content": opening}],
        eval_result=None,
        fsm_turn_count=0,
        fsm_active_node="greeting",
        last_audio_key=0,
        awaiting_checkout=False,
    )
    st.rerun()


# ===========================================================================
# Справочник препаратов (поиск)
# ===========================================================================

def _eapteka_price_for_drug(db, drug_name: str):
    """Ищет цену и количество в eapteka по первому слову названия препарата."""
    short = drug_name.split()[0] if drug_name else ""
    if len(short) < 3:
        return None, 0
    matches = db.search_eapteka_products(short, limit=1)
    if not matches:
        return None, 0
    row = matches[0]
    raw_price = row.get("price") or row.get("discount_price")
    price = raw_price if raw_price and raw_price > 0 else None
    stock_qty = row.get("stock_quantity") or (1 if row.get("in_stock") else 0)
    return price, stock_qty


def _search_drugs(query: str) -> list:
    """
    Ищет препараты по запросу: сначала по названию в eapteka_products
    (там есть цена и наличие), потом дополняет из Vidal по показаниям.
    """
    from database.vidal_db import VidalDB

    db_path = str(Path(__file__).parent / "database" / "vidal_drugs.db")
    db = VidalDB(db_path=db_path)

    results = []
    seen_names = set()

    # 1. Поиск в eapteka_products (цена + наличие сразу)
    eapteka_rows = db.search_eapteka_products(query, limit=10)
    for row in eapteka_rows:
        name_lower = row["name"].lower()
        if name_lower in seen_names:
            continue
        seen_names.add(name_lower)
        raw_price = row.get("price") or row.get("discount_price")
        results.append({
            "name": row["name"],
            "price": raw_price if raw_price and raw_price > 0 else None,
            "stock_quantity": row.get("stock_quantity") or (1 if row.get("in_stock") else 0),
            "indications": "",
            "source": "eapteka",
        })

    # 2. Поиск в Vidal по показаниям (для тех, кого нет в eapteka)
    vidal_rows = db.find_by_indication(query, limit=10)
    for row in vidal_rows:
        name_lower = row["name"].lower()
        if name_lower in seen_names:
            continue
        seen_names.add(name_lower)

        indications = db.get_indications_for_drug(row["id"])

        price, stock_qty = _eapteka_price_for_drug(db, row["name"])
        results.append({
            "name": row["name"],
            "price": price,
            "stock_quantity": stock_qty,
            "indications": "; ".join(indications[:3]) if indications else "",
            "source": "vidal",
        })

    # Также поиск по названию в Vidal (FTS)
    try:
        fts_rows = db.search(query, limit=10)
        for row in fts_rows:
            name_lower = row["name"].lower()
            if name_lower in seen_names:
                continue
            seen_names.add(name_lower)

            indications = db.get_indications_for_drug(row["id"])
            price, stock_qty = _eapteka_price_for_drug(db, row["name"])
            results.append({
                "name": row["name"],
                "price": price,
                "stock_quantity": stock_qty,
                "indications": "; ".join(indications[:3]) if indications else "",
                "source": "vidal",
            })
    except Exception:
        pass

    return results[:15]


def _render_drug_reference():
    """Справочник препаратов с поиском внутри expander."""
    with st.expander("Справочник препаратов", expanded=False):
        query = st.text_input(
            "Поиск препарата (название, показание, симптом)",
            key="drug_search_query",
            placeholder="например: парацетамол, ОРВИ, головная боль",
        )

        if not query or len(query) < 2:
            st.caption("Введите запрос (минимум 2 символа)")
            return

        cache_key = "drug_search_cache"
        cached = st.session_state.get(cache_key)
        if cached and cached.get("query") == query:
            drugs = cached["results"]
        else:
            drugs = _search_drugs(query)
            st.session_state[cache_key] = {"query": query, "results": drugs}

        if not drugs:
            st.info("Ничего не найдено. Попробуйте другой запрос.")
            return

        st.caption(f"Найдено: {len(drugs)}")
        for drug in drugs:
            price_str = f"{drug['price']:.0f} руб." if drug["price"] else "нет данных"
            stock_qty = drug["stock_quantity"] or 0
            stock_str = f"{stock_qty} шт." if stock_qty else "нет данных"
            ind_str = drug["indications"] if drug["indications"] else ""

            line = f"**{drug['name']}** -- {price_str} | В наличии: {stock_str}"
            if ind_str:
                line += f"  \nПоказания: {ind_str}"
            st.markdown(line)
            st.divider()


# ===========================================================================
# Страница: активный диалог
# ===========================================================================

def page_dialog():
    session_mgr, dialog_mgr, dialog_db, completion_detector = get_components()
    user_id = st.session_state.user_id
    scenario = st.session_state.scenario_obj

    if scenario is None:
        st.error("Сценарий не найден. Вернитесь к выбору темы.")
        if st.button("К выбору темы"):
            st.session_state.update(page="select", scenario_id=None, scenario_obj=None)
            st.rerun()
        return

    with st.sidebar:
        st.metric("Реплик", st.session_state.message_count)
        llm_cfg = st.session_state.get("llm_config", {})
        st.caption(
            f"LLM: {LLM_PROVIDERS.get(llm_cfg.get('api_type', ''), '?')} / "
            f"{llm_cfg.get('model', '?')}"
        )

        st.divider()
        if st.button("Завершить диалог"):
            finish_dialog(user_id, scenario, session_mgr, dialog_db, forced=True)
            st.rerun()

    st.title("Диалог с пациентом")

    # Карточка персоны — показывается один раз, до первой реплики студента
    demo = scenario.medical_profile.patient_demographics
    gender_str = "Женщина" if demo.gender == "female" else "Мужчина"
    flags = []
    if demo.breastfeeding:
        flags.append("кормящая мать")
    if demo.pregnant:
        flags.append("беременна")
    flags_str = (", " + ", ".join(flags)) if flags else ""
    st.info(f"Пациент: {gender_str}, {demo.age} лет{flags_str}")

    _render_drug_reference()

    for msg in st.session_state.messages:
        avatar = "user" if msg["role"] == "pharmacist" else "assistant"
        with st.chat_message(avatar):
            label = "Вы" if msg["role"] == "pharmacist" else "Пациент"
            st.markdown(f"**{label}:** {msg['content']}")
    # --- Фаза оплаты: студент озвучивает итог ---
    if st.session_state.get("awaiting_checkout"):
        pdata = st.session_state.get("pending_purchase_completion", {})
        st.success("Клиент готов к покупке. Озвучьте итоговый список препаратов и общую сумму.")
        checkout_input = st.chat_input("Итого: [препараты] — [сумма] руб.")
        if checkout_input:
            st.session_state.messages.append({"role": "pharmacist", "content": checkout_input})
            st.session_state.message_count += 1
            st.session_state.awaiting_checkout = False
            finish_dialog(user_id, scenario, session_mgr, dialog_db,
                          forced=False, check=pdata.get("check"), last_resp=pdata.get("resp"))
            st.rerun()
        return

    # --- Ввод: голос или текст ---
    audio_key = f"mic_{st.session_state.last_audio_key}"
    recorded = st.audio_input("Записать голосом", key=audio_key)
    if recorded is not None:
        with st.spinner("Распознаю речь..."):
            text = transcribe_audio(recorded.getvalue())
        if text:
            st.session_state.last_audio_key += 1
            process_turn(
                text, user_id, scenario,
                session_mgr, dialog_mgr, dialog_db, completion_detector,
            )
            st.rerun()

    user_input = st.chat_input("Введите ответ фармацевта...")
    if user_input:
        process_turn(
            user_input, user_id, scenario,
            session_mgr, dialog_mgr, dialog_db, completion_detector,
        )
        st.rerun()


def process_turn(text, user_id, scenario, session_mgr, dialog_mgr, dialog_db, completion_detector):
    import time

    session_mgr.add_student_message(user_id, text)
    st.session_state.messages.append({"role": "pharmacist", "content": text})
    st.session_state.message_count += 1

    log_activity("student_msg",
                 scenario=scenario.scenario_id,
                 turn=st.session_state.message_count,
                 text=text)

    st.session_state.turn_meta.append({
        "role": "student", "llm_response_ms": None, "confidence": None,
        "tokens_used": None, "retrieved_drugs_count": None, "model": None,
    })

    history = session_mgr.get_dialog_history(user_id)

    with st.spinner("Пациент отвечает..."):
        t0 = time.monotonic()
        resp = run_async(dialog_mgr.generate_patient_response(
            scenario=scenario,
            student_message=text,
            dialog_history=history,
        ))
        llm_ms = round((time.monotonic() - t0) * 1000)

    if not resp.success:
        st.error(f"Ошибка генерации: {resp.error_message}")
        forced = st.session_state.message_count >= MAX_TURNS
        if forced:
            finish_dialog(user_id, scenario, session_mgr, dialog_db, forced=True)
        return

    session_mgr.add_patient_message(user_id, resp.patient_response)
    st.session_state.messages.append({
        "role": "patient",
        "content": resp.patient_response,
    })

    full_history = session_mgr.get_dialog_history(user_id)
    check = completion_detector.is_dialog_complete(
        patient_response=resp.patient_response,
        dialog_history=full_history,
        min_turns=3,
    )

    log_activity("patient_msg",
                 scenario=scenario.scenario_id,
                 turn=st.session_state.message_count,
                 complete=check["is_complete"],
                 confidence=round(check["confidence"], 2),
                 outcome=check["outcome"],
                 llm_ms=llm_ms,
                 text=resp.patient_response)

    st.session_state.turn_meta.append({
        "role": "patient",
        "llm_response_ms": llm_ms,
        "confidence": check["confidence"],
        "tokens_used": resp.metadata.get("tokens_used") if resp.metadata else None,
        "retrieved_drugs_count": resp.retrieved_drugs_count,
        "model": resp.metadata.get("model") if resp.metadata else None,
        "fsm_phase": st.session_state.fsm_active_node,
    })

    forced = st.session_state.message_count >= MAX_TURNS
    if forced:
        finish_dialog(user_id, scenario, session_mgr, dialog_db,
                      forced=True, check=check, last_resp=resp)
    elif check["is_complete"] and check.get("outcome") == "purchase":
        # Покупка: ждём итоговую реплику студента с чеком
        st.session_state.awaiting_checkout = True
        st.session_state.pending_purchase_completion = {
            "check": check,
            "resp": resp,
        }
    elif check["is_complete"]:
        # Уход без покупки (leave): завершаем сразу
        finish_dialog(user_id, scenario, session_mgr, dialog_db,
                      forced=False, check=check, last_resp=resp)


def finish_dialog(user_id, scenario, session_mgr, dialog_db,
                  forced=False, check=None, last_resp=None):
    from dataclasses import asdict
    from services.scenario_judge import scenario_judge

    full_history = session_mgr.get_dialog_history(user_id)

    log_activity("dialog_end",
                 scenario=scenario.scenario_id,
                 turns=st.session_state.get("message_count", 0),
                 reason="forced" if forced else "natural",
                 outcome=(check or {}).get("outcome", "unknown"),
                 confidence=round((check or {}).get("confidence", 0.0), 2))

    eval_result = None
    eval_dict = None
    try:
        history_dicts = [
            asdict(t) if hasattr(t, '__dataclass_fields__') else t
            for t in full_history
        ]
        eval_result = run_async(scenario_judge.judge(
            dialog_history=history_dicts,
            scenario=scenario,
        ))
        eval_dict = {
            "total_score": eval_result.total_score,
            "grade": eval_result.grade,
            "criteria": {
                "block_a": {
                    "name": "Медицинская корректность",
                    "score": eval_result.block_a.score / 2,
                    "weight": 0.7,
                    "details": ', '.join(eval_result.block_a.error_types) or 'ок',
                },
                "block_b": {
                    "name": "Коммерческая эффективность",
                    "score": float(eval_result.block_b.score),
                    "weight": 0.3,
                    "details": 'аналог предложен' if eval_result.block_b.alternative_offered else 'аналог не предложен',
                },
            },
            "recommendations": eval_result.recommendations,
            "feedback_text": eval_result.feedback_text,
        }
    except Exception as e:
        logger.warning("Ошибка оценки диалога: %s", e, exc_info=True)

    if not check:
        check = {"confidence": 1.0, "outcome": "manual", "signals": ["Завершено вручную"]}

    retrieved = (last_resp.metadata or {}).get("retrieved_drugs", []) if last_resp else []
    saved_dialog_id = None
    try:
        saved_dialog_id = dialog_db.save_dialog(
            user_id=user_id,
            scenario_id=st.session_state.scenario_id,
            scenario_title=scenario.title,
            dialog_history=full_history,
            retrieved_drugs=retrieved,
            evaluation=eval_dict,
            metadata={
                "platform": "streamlit",
                "total_messages": st.session_state.message_count,
                "difficulty": scenario.educational_metadata.difficulty_level.value,
                "completion_reason": "forced" if forced else "natural",
                "completion_confidence": check["confidence"],
                "completion_outcome": check.get("outcome", "unknown"),
                "completion_signals": check.get("signals", []),
                "pharmacist_id": st.session_state.pharmacist_id,
            },
            turn_metadata=st.session_state.turn_meta,
            scenario_generated_at=st.session_state.scenario_generated_at,
            pharmacist_id=st.session_state.pharmacist_id or None,
        )
    except Exception as e:
        logger.error("Ошибка сохранения диалога: %s", e, exc_info=True)
        st.error(f"Не удалось сохранить диалог в базу данных: {e}")

    if eval_result is not None:
        log_activity("dialog_scored",
                     scenario=scenario.scenario_id,
                     dialog_id=saved_dialog_id,
                     score=round(eval_result.total_score, 1),
                     grade=eval_result.grade)

    st.session_state.eval_result = eval_result
    st.session_state.dialog_id = saved_dialog_id
    st.session_state.feedback_submitted = False
    st.session_state.page = "feedback"


# ===========================================================================
# Страница: результаты
# ===========================================================================

def _render_user_feedback(dialog_id):
    """Форма для свободного отзыва пользователя после завершения диалога."""
    _, dialog_db, _, _ = get_components()

    if st.session_state.get("feedback_submitted"):
        st.success("Спасибо за отзыв — он записан.")
        return

    with st.expander("Нашли ошибку или есть пожелания? Напишите здесь", expanded=False):
        text = st.text_area(
            "Если в диалоге были ошибки, неточности или у вас есть пожелания — напишите здесь",
            placeholder="Например: пациент ответил некорректно на вопрос про аллергию...",
            key="user_feedback_text",
            height=120,
        )
        if st.button("Отправить отзыв", key="btn_send_feedback"):
            if text.strip():
                try:
                    dialog_db.save_feedback(
                        text=text.strip(),
                        dialog_id=dialog_id,
                        user_id=st.session_state.user_id,
                        pharmacist_id=st.session_state.pharmacist_id or None,
                    )
                    log_activity("user_feedback", dialog_id=dialog_id, text=text.strip())
                    st.session_state.feedback_submitted = True
                    st.rerun()
                except Exception as e:
                    logger.error("Ошибка сохранения отзыва: %s", e)
                    st.error("Не удалось сохранить отзыв.")
            else:
                st.warning("Введите текст отзыва.")


def page_feedback():
    scenario = st.session_state.scenario_obj
    eval_result = st.session_state.eval_result

    if scenario is None:
        st.error("Сценарий не найден.")
        if st.button("К выбору темы"):
            st.session_state.update(page="select", scenario_id=None, scenario_obj=None)
            st.rerun()
        return

    st.title("Результаты практики")
    st.subheader(scenario.title)

    col1, col2 = st.columns(2)
    col1.metric("Реплик", st.session_state.message_count)
    if eval_result:
        col2.metric("Оценка", f"{eval_result.total_score:.0f} / 100")

    if eval_result:
        if "DRUG_NOT_IN_KG" in eval_result.block_a.error_types:
            st.info(
                "База знаний не содержит данных о рекомендованном препарате — "
                "оценка медицинской корректности ограничена. Раздел в разработке."
            )

        st.divider()
        st.subheader("Обратная связь")
        st.write(eval_result.feedback_text)

        if eval_result.recommendations:
            st.subheader("Рекомендации")
            for rec in eval_result.recommendations:
                st.write(f"- {rec}")

    st.divider()
    _render_user_feedback(st.session_state.dialog_id)

    st.divider()
    col_r, col_n = st.columns(2)

    if col_r.button("Повторить сценарий"):
        session_mgr, _, _, _ = get_components()
        session_mgr.clear_session(st.session_state.user_id)
        scenario = _inject_persona(scenario)
        start_scenario(scenario)

    if col_n.button("Выбрать другую тему"):
        session_mgr, _, _, _ = get_components()
        session_mgr.clear_session(st.session_state.user_id)
        st.session_state.update(
            page="select", scenario_id=None, scenario_obj=None,
            messages=[], message_count=0, turn_meta=[], eval_result=None,
            dialog_id=None, feedback_submitted=False,
        )
        st.rerun()


# ===========================================================================
# Точка входа
# ===========================================================================

def _get_access_password() -> str:
    import os
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
    return os.getenv("APP_PASSWORD", "virtual_pacient_test")


def check_password() -> bool:
    if st.session_state.get("authenticated"):
        return True
    st.title("Виртуальный пациент")
    login = st.text_input("Ваш логин (имя или код)", placeholder="например: Иванов_И или P007")
    pwd = st.text_input("Пароль", type="password")
    if st.button("Войти"):
        if not login.strip():
            st.error("Введите логин")
        elif pwd == _get_access_password():
            st.session_state["authenticated"] = True
            st.session_state["pharmacist_id"] = login.strip()
            st.rerun()
        else:
            st.error("Неверный пароль")
    return False


def main():
    st.set_page_config(
        page_title="Блок практики",
        layout="centered",
    )

    if not check_password():
        return

    init_session()

    llm_cfg = st.session_state.get("llm_config", {})
    _warmup_components(
        api_type=llm_cfg.get("api_type", "gigachat"),
        model=llm_cfg.get("model", "GigaChat"),
        ollama_base_url=llm_cfg.get("ollama_base_url", "http://localhost:11434"),
    )

    page = st.session_state.page
    if page == "select":
        page_select()
    elif page == "dialog":
        page_dialog()
    elif page == "feedback":
        page_feedback()


if __name__ == "__main__":
    main()
