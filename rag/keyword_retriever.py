"""
Keyword-based retriever используя FTS5 полнотекстовый поиск SQLite.

Обёртка над vidal_db.py для интеграции в RAG pipeline.
"""

import logging
import re
from pathlib import Path
from typing import List, Dict, Optional

from database.vidal_db import VidalDB

logger = logging.getLogger(__name__)


class KeywordRetriever:
    """
    Keyword-based retriever на основе FTS5 полнотекстового поиска.

    Использует SQLite FTS5 для быстрого поиска препаратов по ключевым словам.
    Скорость: <50ms

    Преимущества:
    - Очень быстрый (<50 мс)
    - Точный для прямых совпадений
    - Поддерживает морфологию

    Недостатки:
    - Не понимает синонимы
    - Требует точного совпадения слов
    """

    def __init__(self, db_path: Optional[str] = None):
        """
        Инициализация retriever.

        Args:
            db_path: Путь к vidal_drugs.db. Если None, автоопределение.
        """
        self.db = VidalDB(db_path=db_path)
        logger.info(f"KeywordRetriever инициализирован с БД: {self.db.db_path}")

    def _clean_fts5_query(self, query: str) -> str:
        """Очистка и нормализация запроса для FTS5.

        Удаляет спецсимволы, объединяет токены через OR — иначе FTS5
        требует все слова в одном документе (AND по умолчанию), и
        многословные запросы вроде «орви жаропонижающее» дают 0 результатов.
        Токены короче 3 символов отбрасываются.
        """
        cleaned = re.sub(r'[.\(\)\"\'\*\-:\^\°!?,;/\\@#$%&+=<>~`|]+', ' ', query)
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        tokens = [t for t in cleaned.split() if len(t) >= 3]
        if not tokens:
            return cleaned
        return ' OR '.join(tokens)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Поиск препаратов по ключевым словам через FTS5.

        Args:
            query: Поисковый запрос (например, "насморк", "головная боль")
            top_k: Количество результатов для возврата
            filters: Дополнительные фильтры:
                - safe_for_children: bool
                - safe_for_pregnancy: bool
                - otc_only: bool

        Returns:
            Список словарей с информацией о препаратах.
            Каждый словарь содержит:
            - id: int
            - name: str
            - description: str
            - prescription_status: str
            - rank: float (релевантность FTS5)
            - score: float (нормализованный score для hybrid search)

        Example:
            >>> retriever = KeywordRetriever()
            >>> results = retriever.retrieve("кашель", top_k=5)
            >>> print(results[0]['name'])
        """
        if not query or not query.strip():
            logger.warning("Пустой запрос, возвращаем пустой список")
            return []

        # Очистка запроса от специальных символов FTS5
        clean_query = self._clean_fts5_query(query)

        try:
            # Если фильтры заданы, используем комплексный поиск
            if filters:
                results = self.db.find_for_symptoms(
                    symptoms=[clean_query],
                    safe_for_children=filters.get('safe_for_children', False),
                    safe_for_pregnancy=filters.get('safe_for_pregnancy', False),
                    otc_only=filters.get('otc_only', False),
                    limit=top_k * 2  # Берём больше для фильтрации
                )
            else:
                # Простой FTS5 поиск
                results = self.db.search(clean_query, limit=top_k * 2)

            # Fallback: если FTS5 не нашёл — ищем по показаниям (indications)
            if not results:
                logger.info(
                    f"FTS5 не нашёл результатов для '{query}', "
                    f"пробуем поиск по показаниям"
                )
                results = self.db.find_by_indication(clean_query, limit=top_k * 2)

            if not results:
                logger.info(f"Keyword поиск не нашёл результатов для запроса: '{query}'")
                return []

            # Нормализуем scores
            results_with_scores = self._normalize_scores(results[:top_k])

            logger.info(
                f"KeywordRetriever нашёл {len(results_with_scores)} препаратов "
                f"для запроса '{query}'"
            )

            return results_with_scores

        except Exception as e:
            logger.error(f"Ошибка при keyword поиске: {e}", exc_info=True)
            return []

    def _normalize_scores(self, results: List[Dict]) -> List[Dict]:
        """
        Нормализовать FTS5 rank scores в диапазон [0, 1].

        FTS5 возвращает отрицательные rank scores (чем меньше, тем лучше).
        Нормализуем их в [0, 1] для комбинации с semantic search.

        Args:
            results: Список результатов с полем 'rank'

        Returns:
            Результаты с добавленным полем 'score' (0-1)
        """
        if not results:
            return results

        # FTS5 rank - отрицательные числа, чем меньше (более отрицательное), тем релевантнее
        # Преобразуем: max_rank -> 1.0, min_rank -> 0.0
        ranks = [r.get('rank', 0) for r in results]
        min_rank = min(ranks)
        max_rank = max(ranks)

        if min_rank == max_rank:
            # Все ранги одинаковые
            for result in results:
                result['score'] = 1.0
        else:
            # Нормализация: более отрицательный rank -> выше score
            for result in results:
                rank = result.get('rank', 0)
                # Инвертируем: min_rank (самый релевантный) -> 1.0
                normalized = 1.0 - (rank - min_rank) / (max_rank - min_rank)
                result['score'] = max(0.0, min(1.0, normalized))

        return results

    def get_drug_details(self, drug_id: int) -> Optional[Dict]:
        """
        Получить полную информацию о препарате.

        Args:
            drug_id: ID препарата

        Returns:
            Словарь с полной информацией о препарате или None
        """
        return self.db.get_drug_full_info(drug_id)

    def search_by_indication(self, indication: str, top_k: int = 5) -> List[Dict]:
        """
        Поиск препаратов по показанию к применению.

        Args:
            indication: Показание (например, "кашель")
            top_k: Количество результатов

        Returns:
            Список препаратов
        """
        results = self.db.find_by_indication(indication, limit=top_k)
        return self._normalize_scores(results)

    def search_by_substance(self, substance: str, top_k: int = 5) -> List[Dict]:
        """
        Поиск препаратов по активному веществу.

        Args:
            substance: Название активного вещества
            top_k: Количество результатов

        Returns:
            Список препаратов
        """
        results = self.db.find_by_substance(substance, limit=top_k)
        # Для substance поиска нет rank, добавляем score=1.0
        for result in results:
            result['score'] = 1.0
        return results


# =============================================================================
# ПРИМЕР ИСПОЛЬЗОВАНИЯ
# =============================================================================

if __name__ == '__main__':
    # Инициализация
    retriever = KeywordRetriever()

    # Простой поиск
    print("=== Keyword Search: насморк ===")
    results = retriever.retrieve("насморк", top_k=5)
    for drug in results:
        print(f"- {drug['name']} (score: {drug['score']:.3f}, rank: {drug.get('rank', 'N/A')})")

    # Поиск с фильтрами
    print("\n=== Keyword Search: грипп (безопасно для детей, OTC) ===")
    results = retriever.retrieve(
        "грипп",
        top_k=5,
        filters={'safe_for_children': True, 'otc_only': True}
    )
    for drug in results:
        print(f"- {drug['name']} (score: {drug['score']:.3f})")

    # Поиск по активному веществу
    print("\n=== Search by Substance: Парацетамол ===")
    results = retriever.search_by_substance("Парацетамол", top_k=3)
    for drug in results:
        print(f"- {drug['name']}")
