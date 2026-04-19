"""
RAG Pipeline - главный модуль интеграции.

Объединяет Vectorizer, Retriever и Generator в единый пайплайн
для генерации ответов виртуального пациента с grounding в БД Видаль.
"""

import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from database.vidal_db import VidalDB
from .vectorizer import DrugVectorizer
from .retriever import FAISSRetriever
from .generator import LLMGenerator

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    RAG (Retrieval-Augmented Generation) Pipeline.

    Полный цикл:
    1. Векторизация запроса пациента
    2. Retrieval релевантных препаратов из БД через FAISS
    3. Генерация ответа с LLM используя контекст препаратов
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        vectorizer: Optional[DrugVectorizer] = None,
        retriever: Optional[FAISSRetriever] = None,
        generator: Optional[LLMGenerator] = None,
        top_k: int = 5
    ):
        """
        Инициализация RAG pipeline.

        Args:
            db_path: Путь к БД Видаль
            vectorizer: Инстанс векторизатора (если None, создастся новый)
            retriever: Инстанс retriever (если None, создастся новый)
            generator: Инстанс генератора (если None, создастся новый)
            top_k: Количество препаратов для retrieval
        """
        self.db = VidalDB(db_path)
        self.top_k = top_k

        # Инициализация компонентов
        self.vectorizer = vectorizer or DrugVectorizer()
        self.retriever = retriever or FAISSRetriever(
            embedding_dim=self.vectorizer.embedding_dim
        )
        self.generator = generator

        self._is_indexed = False

        logger.info("RAGPipeline инициализирован")

    def build_index(
        self,
        search_query: str = "*",
        limit: int = 10000,
        save_path: Optional[str] = None
    ) -> Dict:
        """
        Построить FAISS индекс из БД препаратов.

        Args:
            search_query: FTS запрос для фильтрации препаратов
            limit: Максимальное количество препаратов
            save_path: Путь для сохранения индекса (опционально)

        Returns:
            Статистика индексации
        """
        logger.info("Начало индексации препаратов...")

        # Загрузка препаратов из БД
        if search_query == "*":
            # Загружаем все препараты через простой SQL
            query = "SELECT * FROM drugs ORDER BY id LIMIT ?"
            drugs = self.db._execute_query(query, (limit,))
        else:
            drugs = self.db.search(search_query, limit=limit)

        if not drugs:
            raise ValueError("Не найдено препаратов для индексации")

        logger.info(f"Загружено {len(drugs)} препаратов из БД")

        # Получение полной информации (с активными веществами, показаниями)
        enriched_drugs = []
        for drug in drugs:
            full_info = self.db.get_drug_full_info(drug['id'])
            if full_info:
                enriched_drugs.append(full_info)

        logger.info(f"Обогащено {len(enriched_drugs)} препаратов")

        # Векторизация
        embeddings, drug_ids = self.vectorizer.encode_drugs(
            enriched_drugs,
            batch_size=32,
            show_progress=True
        )

        # Добавление в FAISS индекс
        self.retriever.add_drugs(embeddings, drug_ids)

        self._is_indexed = True

        # Сохранение индекса (опционально)
        if save_path:
            self.save_index(save_path)

        stats = {
            "total_drugs_indexed": len(drug_ids),
            "embedding_dim": self.vectorizer.embedding_dim,
            "index_type": self.retriever.index_type,
            "is_indexed": self._is_indexed
        }

        logger.info(f"Индексация завершена: {stats}")
        return stats

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None
    ) -> Tuple[List[Dict], List[float]]:
        """
        Найти релевантные препараты по запросу.

        Args:
            query: Запрос пациента
            top_k: Количество результатов (если None, использует self.top_k)

        Returns:
            Tuple[drugs, scores]:
                - drugs: Список словарей с информацией о препаратах
                - scores: Список скоров релевантности
        """
        if not self._is_indexed:
            raise RuntimeError(
                "Индекс не построен. Вызовите build_index() или load_index() сначала"
            )

        k = top_k or self.top_k

        # Векторизация запроса
        query_embedding = self.vectorizer.encode_query(query)

        # Поиск в FAISS
        drug_ids, scores = self.retriever.search(query_embedding, top_k=k)

        # Получение полной информации о препаратах
        drugs = []
        for drug_id in drug_ids:
            drug_info = self.db.get_drug_full_info(drug_id)
            if drug_info:
                drugs.append(drug_info)

        top_score = scores[0] if scores else 0.0
        logger.info(
            "Retrieval для '%s...': найдено %d препаратов, топ score: %.3f",
            query[:50], len(drugs), top_score
        )

        return drugs, scores

    async def generate(
        self,
        query: str,
        conversation_history: Optional[List[Dict]] = None,
        top_k: Optional[int] = None
    ) -> Dict:
        """
        Полный цикл RAG: retrieval + generation.

        Args:
            query: Запрос фармацевта к пациенту
            conversation_history: История диалога
            top_k: Количество препаратов для retrieval

        Returns:
            Результат генерации с метаданными:
            {
                'response': str,
                'retrieved_drugs': List[Dict],
                'scores': List[float],
                'model': str,
                'finish_reason': str
            }
        """
        if not self.generator:
            raise RuntimeError("LLM Generator не инициализирован")

        # Retrieval
        drugs, scores = self.retrieve(query, top_k=top_k)

        # Generation
        result = await self.generator.generate(
            patient_query=query,
            retrieved_drugs=drugs,
            conversation_history=conversation_history
        )

        # Добавляем информацию о retrieval
        result['retrieved_drugs'] = [
            {
                'id': drug['id'],
                'name': drug['name'],
                'score': score
            }
            for drug, score in zip(drugs, scores)
        ]
        result['scores'] = scores

        return result

    async def generate_baseline(
        self,
        query: str,
        conversation_history: Optional[List[Dict]] = None
    ) -> Dict:
        """
        Генерация без RAG (baseline для эксперимента).

        Args:
            query: Запрос фармацевта
            conversation_history: История диалога

        Returns:
            Результат baseline генерации
        """
        if not self.generator:
            raise RuntimeError("LLM Generator не инициализирован")

        result = await self.generator.generate_baseline(
            patient_query=query,
            conversation_history=conversation_history
        )

        return result

    def save_index(self, save_dir: str) -> None:
        """
        Сохранить индекс и эмбеддинги на диск.

        Args:
            save_dir: Директория для сохранения
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        # Сохранение FAISS индекса
        index_path = save_path / "faiss.index"
        self.retriever.save_index(str(index_path))

        logger.info(f"Индекс сохранен в {save_dir}")

    def load_index(self, load_dir: str) -> None:
        """
        Загрузить индекс с диска.

        Args:
            load_dir: Директория с сохраненным индексом
        """
        load_path = Path(load_dir)
        index_path = load_path / "faiss.index"

        if not index_path.exists():
            raise FileNotFoundError(f"Индекс не найден: {index_path}")

        # Загрузка FAISS индекса
        self.retriever.load_index(str(index_path))

        self._is_indexed = True

        logger.info(f"Индекс загружен из {load_dir}")

    def get_stats(self) -> Dict:
        """
        Получить статистику pipeline.

        Returns:
            Словарь со статистикой
        """
        db_stats = self.db.get_stats()
        retriever_stats = self.retriever.get_stats() if self._is_indexed else {}

        return {
            "database": db_stats,
            "retriever": retriever_stats,
            "is_indexed": self._is_indexed,
            "top_k": self.top_k,
            "embedding_dim": self.vectorizer.embedding_dim
        }


if __name__ == '__main__':
    import asyncio

    async def test_pipeline():
        """Тестирование полного RAG pipeline."""
        print("=== RAG Pipeline Test ===\n")

        # Инициализация
        print("1. Инициализация pipeline...")
        pipeline = RAGPipeline(top_k=3)

        # Построение индекса
        print("\n2. Построение FAISS индекса...")
        stats = pipeline.build_index(
            search_query="кашель OR грипп OR ОРВИ OR температура",
            limit=500
        )
        print(f"   Проиндексировано препаратов: {stats['total_drugs_indexed']}")

        # Тестовый retrieval
        print("\n3. Тест retrieval...")
        query = "У меня кашель и высокая температура 38.5"
        drugs, scores = pipeline.retrieve(query, top_k=5)

        print(f"   Запрос: '{query}'")
        print(f"   Найдено препаратов: {len(drugs)}")
        for i, (drug, score) in enumerate(zip(drugs, scores), 1):
            print(f"   {i}. {drug['name']} (score: {score:.3f})")

        # Статистика
        print("\n4. Статистика pipeline:")
        pipeline_stats = pipeline.get_stats()
        print(f"   Препаратов в БД: {pipeline_stats['database']['total_drugs']:,}")
        print(f"   Проиндексировано: {pipeline_stats['retriever']['total_drugs']}")
        print(f"   Размерность: {pipeline_stats['embedding_dim']}")

        # Note: LLM генерация требует API ключ
        print("\n5. LLM генерация требует API ключ GigaChat/OpenAI")
        print("   Для тестирования добавьте generator в __init__")

    asyncio.run(test_pipeline())
