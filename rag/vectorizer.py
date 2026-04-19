"""
Векторизация препаратов из БД Видаль.

Использует sentence-transformers (all-MiniLM-L6-v2) для создания 384-мерных эмбеддингов.
"""

import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class DrugVectorizer:
    """
    Векторизатор препаратов для RAG pipeline.

    Создает семантические эмбеддинги препаратов на основе:
    - Названия препарата
    - Описания
    - Показаний к применению
    - Активных веществ
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        cache_dir: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        Инициализация векторизатора.

        Args:
            model_name: Название модели из sentence-transformers
            cache_dir: Директория для кеширования модели
            device: Устройство для вычислений ('cpu', 'cuda', 'mps')
        """
        self.model_name = model_name

        logger.info(f"Загрузка модели {model_name}...")
        self.model = SentenceTransformer(
            model_name,
            cache_folder=cache_dir,
            device=device
        )
        logger.info(f"Модель загружена. Размерность эмбеддингов: {self.model.get_sentence_embedding_dimension()}")

    @property
    def embedding_dim(self) -> int:
        """Размерность векторного представления."""
        return self.model.get_sentence_embedding_dimension()

    def prepare_drug_text(self, drug: Dict) -> str:
        """
        Подготовка текста препарата для векторизации.

        Комбинирует название, описание, показания и активные вещества
        в единый текст для эмбеддинга.

        Args:
            drug: Словарь с информацией о препарате из БД

        Returns:
            Подготовленный текст для векторизации
        """
        parts = []

        # Название препарата (важнейшая часть)
        if drug.get('name'):
            parts.append(f"Препарат: {drug['name']}")

        # Описание
        if drug.get('description'):
            desc = drug['description'][:500]  # Ограничиваем длину
            parts.append(f"Описание: {desc}")

        # Активные вещества
        if drug.get('active_substances'):
            substances = drug['active_substances']
            if isinstance(substances, list):
                substances_str = ', '.join(substances[:5])  # Топ-5
            else:
                substances_str = substances
            parts.append(f"Действующие вещества: {substances_str}")

        # Показания к применению
        if drug.get('indications'):
            indications = drug['indications']
            if isinstance(indications, list):
                indications_str = ', '.join(indications[:10])  # Топ-10
            else:
                indications_str = indications
            parts.append(f"Показания: {indications_str}")

        return ". ".join(parts)

    def encode_drug(self, drug: Dict) -> np.ndarray:
        """
        Векторизовать один препарат.

        Args:
            drug: Словарь с информацией о препарате

        Returns:
            Вектор-эмбеддинг препарата (numpy array, shape: [embedding_dim])
        """
        text = self.prepare_drug_text(drug)
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding

    def encode_drugs(
        self,
        drugs: List[Dict],
        batch_size: int = 32,
        show_progress: bool = True
    ) -> Tuple[np.ndarray, List[int]]:
        """
        Векторизовать список препаратов.

        Args:
            drugs: Список препаратов из БД
            batch_size: Размер батча для обработки
            show_progress: Показывать progress bar

        Returns:
            Tuple[embeddings, drug_ids]:
                - embeddings: numpy array, shape: [n_drugs, embedding_dim]
                - drug_ids: список ID препаратов в том же порядке
        """
        if not drugs:
            return np.array([]), []

        logger.info(f"Векторизация {len(drugs)} препаратов...")

        # Подготовка текстов
        texts = [self.prepare_drug_text(drug) for drug in drugs]
        drug_ids = [drug['id'] for drug in drugs]

        # Векторизация батчами
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )

        logger.info(f"Векторизация завершена. Shape: {embeddings.shape}")

        return embeddings, drug_ids

    def encode_query(self, query: str) -> np.ndarray:
        """
        Векторизовать поисковый запрос пациента.

        Args:
            query: Текст запроса (например, "болит горло, кашель")

        Returns:
            Вектор-эмбеддинг запроса (numpy array, shape: [embedding_dim])
        """
        embedding = self.model.encode(query, convert_to_numpy=True)
        return embedding

    def save_embeddings(
        self,
        embeddings: np.ndarray,
        drug_ids: List[int],
        save_path: str
    ) -> None:
        """
        Сохранить эмбеддинги на диск.

        Args:
            embeddings: Матрица эмбеддингов
            drug_ids: Список ID препаратов
            save_path: Путь для сохранения (.npz формат)
        """
        np.savez_compressed(
            save_path,
            embeddings=embeddings,
            drug_ids=np.array(drug_ids)
        )
        logger.info(f"Эмбеддинги сохранены: {save_path}")

    @staticmethod
    def load_embeddings(load_path: str) -> Tuple[np.ndarray, List[int]]:
        """
        Загрузить эмбеддинги с диска.

        Args:
            load_path: Путь к файлу .npz

        Returns:
            Tuple[embeddings, drug_ids]
        """
        data = np.load(load_path)
        embeddings = data['embeddings']
        drug_ids = data['drug_ids'].tolist()
        logger.info(f"Эмбеддинги загружены: {load_path}, shape: {embeddings.shape}")
        return embeddings, drug_ids


if __name__ == '__main__':
    # Пример использования
    from pathlib import Path

    from database.vidal_db import VidalDB

    # Инициализация
    db = VidalDB()
    vectorizer = DrugVectorizer()

    # Загрузка препаратов
    print("Загрузка препаратов из БД...")
    drugs = db.search("кашель OR грипп OR ОРВИ", limit=100)

    # Векторизация
    print(f"Векторизация {len(drugs)} препаратов...")
    embeddings, drug_ids = vectorizer.encode_drugs(drugs)

    print(f"Готово! Shape: {embeddings.shape}")
    print(f"Drug IDs: {drug_ids[:5]}...")

    # Тест векторизации запроса
    query = "У меня кашель и высокая температура"
    query_embedding = vectorizer.encode_query(query)
    print(f"\nQuery embedding shape: {query_embedding.shape}")
