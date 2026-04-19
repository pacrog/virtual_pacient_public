"""
Фикстуры для тестов виртуального пациента.
"""

import sys
from pathlib import Path

import pytest

# Настройка путей для импорта модулей проекта
PROJECT_ROOT = Path(__file__).parent.parent
DATABASE_DIR = PROJECT_ROOT / "database"

sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================================
# Database fixtures
# ============================================================================

@pytest.fixture(scope="session")
def db_path() -> str:
    """Путь к БД Vidal."""
    path = str(DATABASE_DIR / "vidal_drugs.db")
    if not Path(path).exists():
        pytest.skip("vidal_drugs.db not found")
    return path


@pytest.fixture(scope="session")
def vidal_db(db_path):
    """Экземпляр VidalDB."""
    from database.vidal_db import VidalDB
    return VidalDB(db_path=db_path)


# ============================================================================
# RAG component fixtures
# ============================================================================

@pytest.fixture(scope="session")
def keyword_retriever(db_path):
    """KeywordRetriever для тестов."""
    from rag.keyword_retriever import KeywordRetriever
    return KeywordRetriever(db_path=db_path)


@pytest.fixture
def completion_detector():
    """DialogCompletionDetector для тестов."""
    from core.dialog_completion_detector import DialogCompletionDetector
    return DialogCompletionDetector()
