"""
Тесты для KeywordRetriever — поиск препаратов через FTS5 и показания.
"""

import pytest


class TestKeywordRetriever:
    """Тесты KeywordRetriever."""

    def test_search_drug_name_returns_results(self, keyword_retriever):
        """FTS5 поиск по имени препарата возвращает результаты."""
        results = keyword_retriever.retrieve("Парацетамол", top_k=5)
        assert len(results) > 0
        assert all("name" in r for r in results)

    def test_search_indication_returns_results(self, keyword_retriever):
        """Поиск по симптому (через fallback на indications) возвращает результаты."""
        results = keyword_retriever.retrieve("кашель", top_k=5)
        assert len(results) > 0

    def test_search_empty_query(self, keyword_retriever):
        """Пустой запрос возвращает пустой список."""
        results = keyword_retriever.retrieve("", top_k=5)
        assert results == []

    def test_search_whitespace_query(self, keyword_retriever):
        """Запрос из пробелов возвращает пустой список."""
        results = keyword_retriever.retrieve("   ", top_k=5)
        assert results == []

    def test_search_respects_top_k(self, keyword_retriever):
        """Количество результатов не превышает top_k."""
        results = keyword_retriever.retrieve("Парацетамол", top_k=3)
        assert len(results) <= 3

    def test_search_results_have_score(self, keyword_retriever):
        """Результаты содержат нормализованный score."""
        results = keyword_retriever.retrieve("Парацетамол", top_k=5)
        assert len(results) > 0
        for r in results:
            assert "score" in r
            assert 0.0 <= r["score"] <= 1.0

    def test_search_special_chars_cleaned(self, keyword_retriever):
        """Спецсимволы FTS5 очищаются без ошибок."""
        # Не должно выбросить ошибку
        results = keyword_retriever.retrieve("кашель (сухой)", top_k=5)
        assert isinstance(results, list)

    def test_search_by_indication_method(self, keyword_retriever):
        """Прямой поиск по показаниям работает."""
        results = keyword_retriever.search_by_indication("кашель", top_k=5)
        assert len(results) > 0

    def test_search_by_substance(self, keyword_retriever):
        """Поиск по активному веществу работает."""
        results = keyword_retriever.search_by_substance("Хлоргексидин", top_k=5)
        assert len(results) > 0
        for r in results:
            assert r["score"] == 1.0


class TestVidalDB:
    """Тесты прямого доступа к БД."""

    def test_fts_index_populated(self, vidal_db):
        """FTS5 индекс содержит записи."""
        count = vidal_db.get_fts_count()
        assert count > 0

    def test_stats_available(self, vidal_db):
        """Статистика БД доступна."""
        stats = vidal_db.get_stats()
        assert len(stats) > 0

    def test_search_by_name_like(self, vidal_db):
        """LIKE-поиск по имени работает."""
        results = vidal_db.search_by_name("Парацетамол", limit=5)
        assert len(results) > 0

    def test_find_by_indication(self, vidal_db):
        """Поиск по показаниям работает."""
        results = vidal_db.find_by_indication("кашель", limit=5)
        assert len(results) > 0
