"""
FAISS-based retriever для поиска релевантных препаратов.

Использует FAISS (Facebook AI Similarity Search) для быстрого
семантического поиска препаратов по векторным представлениям.
"""

import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np
import faiss

logger = logging.getLogger(__name__)


class FAISSRetriever:
    """
    Retriever на основе FAISS для поиска релевантных препаратов.

    Использует cosine similarity для поиска наиболее похожих препаратов
    по векторным представлениям.
    """

    def __init__(
        self,
        embedding_dim: int = 384,
        index_type: str = "flat",
        metric: str = "cosine"
    ):
        """
        Инициализация retriever.

        Args:
            embedding_dim: Размерность векторов (384 для all-MiniLM-L6-v2)
            index_type: Тип FAISS индекса ('flat', 'ivf', 'hnsw')
            metric: Метрика расстояния ('cosine', 'l2')
        """
        self.embedding_dim = embedding_dim
        self.index_type = index_type
        self.metric = metric

        # Создаем FAISS индекс
        self.index = self._create_index()
        self.drug_ids: List[int] = []
        self.is_trained = False

        logger.info(
            f"FAISSRetriever инициализирован: "
            f"dim={embedding_dim}, type={index_type}, metric={metric}"
        )

    def _create_index(self) -> faiss.Index:
        """
        Создать FAISS индекс в зависимости от типа и метрики.

        Returns:
            FAISS индекс
        """
        if self.metric == "cosine":
            # Для cosine similarity нормализуем векторы и используем inner product
            if self.index_type == "flat":
                index = faiss.IndexFlatIP(self.embedding_dim)
            elif self.index_type == "ivf":
                # IVF index для больших датасетов (>10K)
                quantizer = faiss.IndexFlatIP(self.embedding_dim)
                index = faiss.IndexIVFFlat(
                    quantizer,
                    self.embedding_dim,
                    100,  # nlist - количество кластеров
                    faiss.METRIC_INNER_PRODUCT
                )
            elif self.index_type == "hnsw":
                # HNSW index для очень больших датасетов
                index = faiss.IndexHNSWFlat(
                    self.embedding_dim,
                    32,  # M - количество связей
                    faiss.METRIC_INNER_PRODUCT
                )
            else:
                raise ValueError(f"Неизвестный тип индекса: {self.index_type}")

        elif self.metric == "l2":
            # Euclidean distance
            if self.index_type == "flat":
                index = faiss.IndexFlatL2(self.embedding_dim)
            elif self.index_type == "ivf":
                quantizer = faiss.IndexFlatL2(self.embedding_dim)
                index = faiss.IndexIVFFlat(
                    quantizer,
                    self.embedding_dim,
                    100,
                    faiss.METRIC_L2
                )
            elif self.index_type == "hnsw":
                index = faiss.IndexHNSWFlat(
                    self.embedding_dim,
                    32,
                    faiss.METRIC_L2
                )
            else:
                raise ValueError(f"Неизвестный тип индекса: {self.index_type}")
        else:
            raise ValueError(f"Неизвестная метрика: {self.metric}")

        return index

    def _normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Нормализовать векторы для cosine similarity.

        Args:
            embeddings: Матрица векторов

        Returns:
            Нормализованные векторы
        """
        if self.metric == "cosine":
            # L2 нормализация для cosine similarity
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            return embeddings / (norms + 1e-10)
        return embeddings

    def add_drugs(
        self,
        embeddings: np.ndarray,
        drug_ids: List[int]
    ) -> None:
        """
        Добавить препараты в индекс.

        Args:
            embeddings: Матрица эмбеддингов, shape: [n_drugs, embedding_dim]
            drug_ids: Список ID препаратов
        """
        if embeddings.shape[0] != len(drug_ids):
            raise ValueError(
                f"Количество эмбеддингов ({embeddings.shape[0]}) "
                f"не совпадает с количеством ID ({len(drug_ids)})"
            )

        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Размерность эмбеддингов ({embeddings.shape[1]}) "
                f"не совпадает с ожидаемой ({self.embedding_dim})"
            )

        # Нормализация для cosine similarity
        normalized_embeddings = self._normalize_embeddings(embeddings)

        # Обучение индекса (для IVF)
        if self.index_type == "ivf" and not self.is_trained:
            logger.info("Обучение IVF индекса...")
            self.index.train(normalized_embeddings)
            self.is_trained = True

        # Добавление векторов в индекс
        self.index.add(normalized_embeddings.astype('float32'))
        self.drug_ids.extend(drug_ids)

        logger.info(
            f"Добавлено {len(drug_ids)} препаратов. "
            f"Всего в индексе: {self.index.ntotal}"
        )

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5
    ) -> Tuple[List[int], List[float]]:
        """
        Поиск top-K наиболее релевантных препаратов.

        Args:
            query_embedding: Вектор запроса, shape: [embedding_dim]
            top_k: Количество результатов

        Returns:
            Tuple[drug_ids, scores]:
                - drug_ids: Список ID препаратов
                - scores: Список скоров (similarity scores)
        """
        if self.index.ntotal == 0:
            logger.warning("Индекс пуст!")
            return [], []

        # Нормализация запроса
        query = query_embedding.reshape(1, -1)
        normalized_query = self._normalize_embeddings(query)

        # Установка nprobe для IVF
        if self.index_type == "ivf" and self.is_trained:
            self.index.nprobe = 10  # Количество кластеров для поиска

        # Поиск
        distances, indices = self.index.search(
            normalized_query.astype('float32'),
            min(top_k, self.index.ntotal)
        )

        # Извлечение результатов
        retrieved_drug_ids = [self.drug_ids[idx] for idx in indices[0]]
        scores = distances[0].tolist()

        # Для cosine similarity (inner product) scores уже в диапазоне [0, 1]
        # Для L2 нужно инвертировать (меньше расстояние = больше похожесть)
        if self.metric == "l2":
            scores = [1.0 / (1.0 + score) for score in scores]

        return retrieved_drug_ids, scores

    def batch_search(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 5
    ) -> Tuple[List[List[int]], List[List[float]]]:
        """
        Batch поиск для нескольких запросов.

        Args:
            query_embeddings: Матрица запросов, shape: [n_queries, embedding_dim]
            top_k: Количество результатов на запрос

        Returns:
            Tuple[all_drug_ids, all_scores]:
                - all_drug_ids: Список списков ID препаратов
                - all_scores: Список списков скоров
        """
        if self.index.ntotal == 0:
            return [[] for _ in range(len(query_embeddings))], \
                   [[] for _ in range(len(query_embeddings))]

        # Нормализация
        normalized_queries = self._normalize_embeddings(query_embeddings)

        # Поиск
        if self.index_type == "ivf" and self.is_trained:
            self.index.nprobe = 10

        distances, indices = self.index.search(
            normalized_queries.astype('float32'),
            min(top_k, self.index.ntotal)
        )

        # Извлечение результатов
        all_drug_ids = []
        all_scores = []

        for i in range(len(query_embeddings)):
            drug_ids = [self.drug_ids[idx] for idx in indices[i]]
            scores = distances[i].tolist()

            if self.metric == "l2":
                scores = [1.0 / (1.0 + score) for score in scores]

            all_drug_ids.append(drug_ids)
            all_scores.append(scores)

        return all_drug_ids, all_scores

    def save_index(self, save_path: str) -> None:
        """
        Сохранить FAISS индекс на диск.

        Args:
            save_path: Путь для сохранения (.index)
        """
        save_dir = Path(save_path).parent
        save_dir.mkdir(parents=True, exist_ok=True)

        # Сохранение индекса
        faiss.write_index(self.index, save_path)

        # Сохранение drug_ids отдельно
        ids_path = str(Path(save_path).with_suffix('.npy'))
        np.save(ids_path, np.array(self.drug_ids))

        logger.info(f"Индекс сохранен: {save_path}")

    def load_index(self, load_path: str) -> None:
        """
        Загрузить FAISS индекс с диска.

        Args:
            load_path: Путь к файлу индекса (.index)
        """
        # Загрузка индекса
        self.index = faiss.read_index(load_path)

        # Загрузка drug_ids
        ids_path = str(Path(load_path).with_suffix('.npy'))
        self.drug_ids = np.load(ids_path).tolist()

        self.is_trained = True

        logger.info(
            f"Индекс загружен: {load_path}, "
            f"количество препаратов: {self.index.ntotal}"
        )

    def get_stats(self) -> Dict:
        """
        Получить статистику индекса.

        Returns:
            Словарь со статистикой
        """
        return {
            "total_drugs": self.index.ntotal,
            "embedding_dim": self.embedding_dim,
            "index_type": self.index_type,
            "metric": self.metric,
            "is_trained": self.is_trained,
        }


if __name__ == '__main__':
    # Пример использования
    from pathlib import Path

    from database.vidal_db import VidalDB
    from rag.vectorizer import DrugVectorizer

    # Инициализация
    db = VidalDB()
    vectorizer = DrugVectorizer()
    retriever = FAISSRetriever(embedding_dim=384, index_type="flat", metric="cosine")

    # Загрузка и векторизация препаратов
    print("Загрузка препаратов...")
    drugs = db.search("кашель OR грипп OR ОРВИ", limit=100)
    print(f"Найдено {len(drugs)} препаратов")

    print("Векторизация...")
    embeddings, drug_ids = vectorizer.encode_drugs(drugs, show_progress=False)

    # Добавление в индекс
    print("Добавление в FAISS индекс...")
    retriever.add_drugs(embeddings, drug_ids)

    # Тестовый поиск
    query = "У меня кашель и высокая температура"
    print(f"\nЗапрос: '{query}'")
    query_embedding = vectorizer.encode_query(query)

    retrieved_ids, scores = retriever.search(query_embedding, top_k=5)

    print("\nРезультаты поиска:")
    for i, (drug_id, score) in enumerate(zip(retrieved_ids, scores), 1):
        drug = db.get_by_id(drug_id)
        print(f"{i}. {drug['name']} (score: {score:.3f})")

    # Статистика
    print("\nСтатистика индекса:")
    stats = retriever.get_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
