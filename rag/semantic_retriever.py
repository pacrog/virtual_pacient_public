"""
Semantic Retriever с FAISS для векторного поиска.

Использует sentence-transformers для создания embeddings и FAISS для быстрого поиска.
Согласно PDF: 40% вес в hybrid search.
"""

import logging
import pickle
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np

from database.vidal_db import VidalDB

logger = logging.getLogger(__name__)


class SemanticRetriever:
    """
    Векторный поиск препаратов через FAISS.

    Функциональность:
    - Создание embeddings с помощью sentence-transformers
    - Индексация препаратов в FAISS
    - Semantic search (косинусное сходство)
    - Кэширование индекса
    """

    def __init__(
        self,
        db_path: str,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        index_cache_path: Optional[str] = None,
        force_rebuild: bool = False
    ):
        """
        Инициализация Semantic Retriever.

        Args:
            db_path: Путь к SQLite базе данных
            model_name: Название модели sentence-transformers
            index_cache_path: Путь для кэша FAISS индекса
            force_rebuild: Принудительная пересборка индекса
        """
        self.db = VidalDB(db_path)
        self.model_name = model_name
        self.force_rebuild = force_rebuild

        # Путь к кэшу индекса
        if index_cache_path is None:
            cache_dir = Path(__file__).parent / 'data' / 'faiss_cache'
            cache_dir.mkdir(parents=True, exist_ok=True)
            self.index_cache_path = cache_dir / 'faiss_index.pkl'
        else:
            self.index_cache_path = Path(index_cache_path)

        self._model = None
        self._faiss_index = None
        self._drug_ids = None

        logger.info(f"SemanticRetriever создан: model={model_name}")
        self._initialize()

    def _initialize(self):
        """Инициализация компонентов (вызывается при создании объекта)."""
        if self._faiss_index is not None:
            return

        logger.info("Инициализация Semantic Retriever...")

        # Импортируем библиотеки только когда нужно
        try:
            from sentence_transformers import SentenceTransformer
            import faiss
        except ImportError as e:
            logger.error(
                f"Не установлены зависимости: {e}\n"
                "Установите: pip install sentence-transformers faiss-cpu"
            )
            raise

        # Загрузка модели
        logger.info(f"Загрузка модели: {self.model_name}")
        self._model = SentenceTransformer(self.model_name)

        # Загрузка или создание индекса
        if not self.force_rebuild and self.index_cache_path.exists():
            logger.info("Загрузка FAISS индекса из кэша...")
            self._load_index()
        else:
            logger.info("Создание нового FAISS индекса...")
            self._build_index()
            self._save_index()

        logger.info(f"Semantic Retriever инициализирован: {len(self._drug_ids)} препаратов")

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Semantic поиск препаратов.

        Args:
            query: Поисковый запрос
            top_k: Количество результатов
            filters: Фильтры (safe_for_children, safe_for_pregnancy, otc_only)

        Returns:
            Список препаратов с score (0-1)
        """
        # Ленивая инициализация
        self._initialize()

        # Создание embedding для запроса
        query_embedding = self._model.encode([query])[0]

        # Поиск через FAISS
        scores, indices = self._faiss_index.search(
            np.array([query_embedding], dtype='float32'),
            k=min(top_k * 3, len(self._drug_ids))  # Берём с запасом для фильтрации
        )

        # Собираем кандидатов и батч-запрашиваем все данные одним SELECT
        candidates = [
            (score, self._drug_ids[idx])
            for score, idx in zip(scores[0], indices[0])
            if 0 <= idx < len(self._drug_ids)
        ]
        drugs_by_id = self.db.get_by_ids([drug_id for _, drug_id in candidates])

        results = []
        for score, drug_id in candidates:
            drug_info = drugs_by_id.get(drug_id)
            if not drug_info:
                continue
            if filters and not self._apply_filters(drug_info, filters):
                continue
            similarity = 1.0 / (1.0 + float(score))
            results.append({**drug_info, 'score': similarity, 'retrieval_method': 'semantic'})
            if len(results) >= top_k:
                break

        return results

    def _build_index(self):
        """Построить FAISS индекс из всех препаратов БД."""
        # Получаем все препараты
        all_drugs = self.db.get_all_drugs()

        if not all_drugs:
            raise RuntimeError("База данных пуста")

        logger.info(f"Создание embeddings для {len(all_drugs)} препаратов...")

        # Создаём тексты для embedding
        texts = []
        drug_ids = []

        for drug in all_drugs:
            # Объединяем важные поля для embedding
            text_parts = []

            if drug.get('name'):
                text_parts.append(drug['name'])

            if drug.get('molecule'):
                text_parts.append(drug['molecule'])

            if drug.get('indications'):
                text_parts.append(drug['indications'][:400])

            if drug.get('contraindications'):
                text_parts.append(drug['contraindications'][:200])

            if drug.get('clinic_pharm_group'):
                text_parts.append(drug['clinic_pharm_group'])

            text = ' '.join(text_parts)

            if text:
                texts.append(text)
                drug_ids.append(drug['id'])

        logger.info(f"Создание embeddings для {len(texts)} текстов...")

        # Создание embeddings батчами
        batch_size = 32
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            embeddings = self._model.encode(batch, show_progress_bar=False)
            all_embeddings.append(embeddings)

            if (i // batch_size) % 10 == 0:
                logger.info(f"  Обработано: {i}/{len(texts)}")

        # Объединяем все embeddings
        embeddings_matrix = np.vstack(all_embeddings).astype('float32')

        # Создание FAISS индекса
        import faiss

        dimension = embeddings_matrix.shape[1]
        logger.info(f"Создание FAISS индекса: dimension={dimension}")

        # Используем IndexFlatL2 для точного поиска
        # (для больших БД можно использовать IndexIVFFlat для ускорения)
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings_matrix)

        self._faiss_index = index
        self._drug_ids = drug_ids

        logger.info(f"FAISS индекс создан: {index.ntotal} векторов")

    def _save_index(self):
        """Сохранить FAISS индекс в кэш."""
        try:
            import faiss

            # Сохраняем индекс и drug_ids
            cache_data = {
                'drug_ids': self._drug_ids,
                'model_name': self.model_name
            }

            # FAISS индекс сохраняем отдельно
            faiss_index_path = self.index_cache_path.with_suffix('.faiss')

            faiss.write_index(self._faiss_index, str(faiss_index_path))

            with open(self.index_cache_path, 'wb') as f:
                pickle.dump(cache_data, f)

            logger.info(f"Индекс сохранён: {self.index_cache_path}")

        except Exception as e:
            logger.error(f"Ошибка сохранения индекса: {e}")

    def _load_index(self):
        """Загрузить FAISS индекс из кэша."""
        try:
            import faiss

            # Загружаем метаданные
            with open(self.index_cache_path, 'rb') as f:
                cache_data = pickle.load(f)

            # Проверяем, что модель та же
            if cache_data.get('model_name') != self.model_name:
                logger.warning("Модель изменилась, пересоздаём индекс")
                self._build_index()
                self._save_index()
                return

            self._drug_ids = cache_data['drug_ids']

            # Загружаем FAISS индекс
            faiss_index_path = self.index_cache_path.with_suffix('.faiss')

            if not faiss_index_path.exists():
                logger.warning("FAISS индекс не найден, создаём новый")
                self._build_index()
                self._save_index()
                return

            self._faiss_index = faiss.read_index(str(faiss_index_path))

            logger.info(f"Индекс загружен из кэша: {len(self._drug_ids)} препаратов")

        except Exception as e:
            logger.error(f"Ошибка загрузки индекса: {e}, создаём новый")
            self._build_index()
            self._save_index()

    def _apply_filters(self, drug: Dict, filters: Dict) -> bool:
        """
        Применить фильтры к препарату.

        Args:
            drug: Информация о препарате
            filters: Словарь фильтров

        Returns:
            True если препарат проходит фильтры
        """
        if filters.get('otc_only'):
            ps = (drug.get('prescription_status') or '').lower()
            if 'по рецепту' in ps:
                return False

        if filters.get('safe_for_pregnancy'):
            if drug.get('pregnancy_status') == 'contraindicated':
                return False

        if filters.get('safe_for_children'):
            if drug.get('children_status') == 'contraindicated':
                return False

        if filters.get('safe_for_liver'):
            if drug.get('liver_status') == 'contraindicated':
                return False

        if filters.get('safe_for_kidney'):
            if drug.get('kidney_status') == 'contraindicated':
                return False

        return True


# =============================================================================
# ПРИМЕР ИСПОЛЬЗОВАНИЯ
# =============================================================================

if __name__ == '__main__':
    # Путь к БД
    db_path = str(Path(__file__).parent.parent / 'database' / 'vidal_drugs.db')

    print("=== SemanticRetriever Тест ===\n")

    # Инициализация (ленивая - ничего не загружается до первого retrieve)
    retriever = SemanticRetriever(
        db_path=db_path,
        force_rebuild=False  # True для пересоздания индекса
    )

    print("Retriever создан (ленивая инициализация)\n")

    # Тест 1: Простой поиск
    print("### ТЕСТ 1: Semantic search ###")
    query1 = "температура насморк головная боль"
    results1 = retriever.retrieve(query1, top_k=5)

    print(f"Query: {query1}")
    print(f"Найдено: {len(results1)}\n")

    for i, drug in enumerate(results1, 1):
        print(f"{i}. {drug['name']} (score: {drug['score']:.3f})")
        print(f"   Показания: {drug.get('indications', '')[:100]}...")
        print()

    # Тест 2: С фильтрами
    print("\n### ТЕСТ 2: С фильтрами (safe_for_children) ###")
    query2 = "кашель"
    results2 = retriever.retrieve(
        query2,
        top_k=5,
        filters={'safe_for_children': True, 'otc_only': True}
    )

    print(f"Query: {query2}")
    print(f"Найдено: {len(results2)}\n")

    for i, drug in enumerate(results2, 1):
        print(f"{i}. {drug['name']} (score: {drug['score']:.3f})")
        print()

    print("=== Тест завершён ===")