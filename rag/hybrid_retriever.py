"""
Hybrid Retriever - комбинация keyword и semantic search.

Объединяет FTS5 keyword search (60%) и FAISS semantic search (40%)
для оптимального баланса точности и гибкости поиска.
"""

import logging
from typing import List, Dict, Optional, Tuple
import asyncio
from pathlib import Path

from .keyword_retriever import KeywordRetriever
from .semantic_retriever import SemanticRetriever

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Гибридный retriever с взвешенной комбинацией keyword и semantic search.

    Архитектура согласно PDF:
    - Keyword search (FTS5): 60% веса - быстрый, точный для прямых совпадений
    - Semantic search (FAISS): 40% веса - гибкий, находит по смыслу

    Оптимизация:
    - Keyword search выполняется первым (быстрый, <50ms)
    - Semantic search - только если keyword вернул <3 результатов
      ИЛИ если запрос содержит синонимы/медицинские термины
    """

    def __init__(
        self,
        keyword_weight: float = 0.6,
        semantic_weight: float = 0.4,
        db_path: Optional[str] = None,
        semantic_retriever: Optional[SemanticRetriever] = None,
        enable_semantic: bool = True,
        semantic_threshold: int = 3
    ):
        """
        Инициализация hybrid retriever.

        Args:
            keyword_weight: Вес keyword search (по умолчанию 0.6)
            semantic_weight: Вес semantic search (по умолчанию 0.4)
            db_path: Путь к vidal_drugs.db
            semantic_retriever: Готовый Semantic retriever (опционально)
            enable_semantic: Включить semantic search (требует sentence-transformers + faiss)
            semantic_threshold: Минимум результатов keyword для пропуска semantic
        """
        # Проверка весов
        assert abs(keyword_weight + semantic_weight - 1.0) < 0.01, \
            f"Сумма весов должна быть 1.0, получено: {keyword_weight + semantic_weight}"

        self.keyword_weight = keyword_weight
        self.semantic_weight = semantic_weight
        self.semantic_threshold = semantic_threshold

        # Инициализация keyword retriever (обязательно)
        self.keyword_retriever = KeywordRetriever(db_path=db_path)

        # Инициализация semantic retriever (опционально)
        self.semantic_retriever = semantic_retriever
        self.semantic_enabled = enable_semantic

        if self.semantic_enabled and self.semantic_retriever is None:
            try:
                # Попытка создать semantic retriever
                logger.info("Создание SemanticRetriever...")
                self.semantic_retriever = SemanticRetriever(db_path=db_path or self.keyword_retriever.db.db_path)
            except Exception as e:
                logger.warning(f"Не удалось создать SemanticRetriever: {e}. Используется только keyword search.")
                self.semantic_enabled = False

        if not self.semantic_enabled:
            logger.warning(
                "Semantic search отключен. "
                "HybridRetriever работает только в keyword режиме. "
                "Для включения semantic search установите: pip install sentence-transformers faiss-cpu"
            )

        logger.info(
            f"HybridRetriever инициализирован: "
            f"keyword={keyword_weight}, semantic={semantic_weight}, "
            f"semantic_enabled={self.semantic_enabled}"
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict] = None,
        force_hybrid: bool = False
    ) -> List[Dict]:
        """
        Гибридный поиск препаратов.

        Стратегия:
        1. Всегда выполняем keyword search (быстрый)
        2. Если keyword результатов >= semantic_threshold И не force_hybrid:
           - Возвращаем только keyword результаты
        3. Иначе:
           - Выполняем semantic search
           - Комбинируем результаты с весами

        Args:
            query: Поисковый запрос
            top_k: Количество результатов
            filters: Фильтры (safe_for_children, safe_for_pregnancy, otc_only)
            force_hybrid: Принудительно использовать semantic search

        Returns:
            Список препаратов с агрегированными scores
        """
        if not query or not query.strip():
            logger.warning("Пустой запрос")
            return []

        # Шаг 1: Keyword search (всегда)
        keyword_results = self.keyword_retriever.retrieve(
            query=query,
            top_k=top_k * 2,  # Берём больше для merge
            filters=filters
        )

        logger.info(f"Keyword search нашёл {len(keyword_results)} результатов")

        # Шаг 2: Решение о semantic search
        should_use_semantic = (
            self.semantic_enabled and (
                force_hybrid or
                len(keyword_results) < self.semantic_threshold
            )
        )

        if not should_use_semantic:
            # Возвращаем только keyword результаты
            logger.info("Semantic search пропущен (достаточно keyword результатов)")
            return keyword_results[:top_k]

        # Шаг 3: Semantic search
        try:
            semantic_results = self._semantic_search(query, top_k * 2, filters)
            logger.info(f"Semantic search нашёл {len(semantic_results)} результатов")
        except Exception as e:
            logger.error(f"Ошибка semantic search: {e}", exc_info=True)
            # Fallback на keyword результаты
            return keyword_results[:top_k]

        # Шаг 4: Комбинирование результатов
        merged_results = self._merge_results(
            keyword_results=keyword_results,
            semantic_results=semantic_results,
            top_k=top_k
        )

        logger.info(f"Hybrid search вернул {len(merged_results)} результатов")

        return merged_results

    def _semantic_search(self, query: str, top_k: int, filters: Optional[Dict] = None) -> List[Dict]:
        """
        Выполнить semantic search через SemanticRetriever.

        Args:
            query: Поисковый запрос
            top_k: Количество результатов
            filters: Фильтры (safe_for_children, safe_for_pregnancy, otc_only)

        Returns:
            Список препаратов со scores
        """
        if not self.semantic_enabled or not self.semantic_retriever:
            return []

        # Делегируем поиск в SemanticRetriever
        return self.semantic_retriever.retrieve(query, top_k, filters)

    def _merge_results(
        self,
        keyword_results: List[Dict],
        semantic_results: List[Dict],
        top_k: int
    ) -> List[Dict]:
        """
        Объединить keyword и semantic результаты с взвешиванием.

        Формула: final_score = keyword_weight * keyword_score + semantic_weight * semantic_score

        Args:
            keyword_results: Результаты keyword search
            semantic_results: Результаты semantic search
            top_k: Количество финальных результатов

        Returns:
            Топ-K препаратов по агрегированному score
        """
        # Создаём индекс для быстрого доступа
        keyword_map = {drug['id']: drug for drug in keyword_results}
        semantic_map = {drug['id']: drug for drug in semantic_results}

        # Все уникальные drug IDs
        all_drug_ids = set(keyword_map.keys()) | set(semantic_map.keys())

        # Вычисляем агрегированные scores
        merged = []
        for drug_id in all_drug_ids:
            # Получаем scores из обоих источников (0.0 если нет)
            keyword_score = keyword_map.get(drug_id, {}).get('score', 0.0)
            semantic_score = semantic_map.get(drug_id, {}).get('score', 0.0)

            # Взвешенная комбинация
            final_score = (
                self.keyword_weight * keyword_score +
                self.semantic_weight * semantic_score
            )

            # Берём данные из keyword результатов (более полные)
            # Или из semantic если нет в keyword
            drug_data = keyword_map.get(drug_id) or semantic_map.get(drug_id)
            if drug_data:
                drug_data_copy = drug_data.copy()
                drug_data_copy['final_score'] = final_score
                drug_data_copy['keyword_score'] = keyword_score
                drug_data_copy['semantic_score'] = semantic_score
                merged.append(drug_data_copy)

        # Сортируем по финальному score (descending)
        merged.sort(key=lambda x: x['final_score'], reverse=True)

        return merged[:top_k]

    async def retrieve_async(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Асинхронная версия retrieve для параллельного выполнения поисков.

        Args:
            query: Поисковый запрос
            top_k: Количество результатов
            filters: Фильтры

        Returns:
            Список препаратов
        """
        # TODO: Реализовать параллельное выполнение keyword + semantic
        # Пока используем синхронную версию
        return self.retrieve(query, top_k, filters)


# =============================================================================
# ПРИМЕР ИСПОЛЬЗОВАНИЯ
# =============================================================================

if __name__ == '__main__':
    # Инициализация (только keyword, semantic не загружен)
    retriever = HybridRetriever()

    # Тест 1: Keyword-only режим
    print("=== Hybrid Search (keyword-only): кашель ===")
    results = retriever.retrieve("кашель", top_k=5)
    for drug in results:
        print(f"- {drug['name']} (score: {drug.get('score', 0):.3f})")

    # Тест 2: С фильтрами
    print("\n=== Hybrid Search с фильтрами: грипп ===")
    results = retriever.retrieve(
        "грипп",
        top_k=5,
        filters={'safe_for_children': True, 'otc_only': True}
    )
    for drug in results:
        print(f"- {drug['name']}")

    # Тест 3: Инициализация с FAISS (автоматически создаётся при enable_semantic=True)
    print("\n=== Пример инициализации с FAISS ===")
    print("""
    # Полная инициализация с semantic search (автоматически):
    hybrid = HybridRetriever(
        keyword_weight=0.6,
        semantic_weight=0.4,
        enable_semantic=True  # SemanticRetriever создаётся автоматически
    )

    # Или с готовым semantic retriever:
    from .semantic_retriever import SemanticRetriever
    semantic_retriever = SemanticRetriever(db_path="database/vidal_drugs.db")

    hybrid = HybridRetriever(
        keyword_weight=0.6,
        semantic_weight=0.4,
        semantic_retriever=semantic_retriever
    )

    results = hybrid.retrieve("заложенность носа", top_k=5, force_hybrid=True)
    """)
