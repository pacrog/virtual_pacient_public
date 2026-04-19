# MIPT Virtual Patient

Telegram-бот тренажёр для фармацевтов — виртуальный пациент с RAG-системой на основе БД Vidal и локальной LLM (Ollama).

## Архитектура

```
├── bot/          # Telegram-бот (aiogram)
├── rag/          # RAG pipeline (retrieval + generation + validation)
├── core/         # Ядро: dialog_manager, session, config
├── services/     # Бизнес-логика: evaluation, lesson, drug_selector
├── models/       # Pydantic модели (Scenario, schemas)
├── routers/      # FastAPI эндпоинты
├── database/     # SQLite БД Vidal (11500+ препаратов)
├── tests/        # Тесты
├── docs/         # Спецификации
├── archive/      # Старые версии (для справки)
├── app_main.py   # FastAPI entry point
└── pyproject.toml
```

## Стек

- **LLM:** Ollama (qwen2.5:7b) — локальная модель
- **БД:** SQLite + FTS5 (полнотекстовый поиск)
- **RAG:** Hybrid retrieval (60% keyword + 40% semantic/FAISS)
- **Bot:** aiogram 3.x
- **API:** FastAPI
- **Validation:** 3-уровневая (hallucination, contraindication, LLM-as-Judge)

## Быстрый старт

```bash
# 1. Установить зависимости
pip install -r requirements.txt

# 2. Запустить Ollama
ollama run qwen2.5:7b

# 3. Настроить .env
cp .env.example .env
# Заполнить BOT_TOKEN и TELEGRAM_BOT_TOKEN

# 4. Запустить бота
python -m bot.bot_runner

# 5. Или запустить FastAPI
uvicorn app_main:app --reload
```

## Тесты

```bash
pytest tests/ -v
```

## Ветки

- `refactor/clean-structure` — текущая разработка (чистая архитектура)
- `tools/scraper` — парсер Vidal.ru (отдельная утилита)
- `local_llm` — предыдущая интеграция Ollama
- `main` — стабильная версия
