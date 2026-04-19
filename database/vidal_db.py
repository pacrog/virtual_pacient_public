"""
Модуль для работы с базой данных препаратов Vidal.

Предоставляет высокоуровневый API для поиска и фильтрации препаратов.

Использование:
    from database.vidal_db import VidalDB

    db = VidalDB()
    drugs = db.search("грипп")
    print(drugs[0]['name'])
"""

import sqlite3
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from contextlib import contextmanager


class VidalDB:
    """Класс для работы с базой данных препаратов Vidal."""

    def __init__(self, db_path: Optional[str] = None):
        """
        Инициализация подключения к БД.

        Args:
            db_path: Путь к файлу БД. Если None, ищет vidal_drugs.db в текущей директории.
        """
        if db_path is None:
            # Автоопределение пути к БД
            current_dir = Path(__file__).parent
            db_path = current_dir / 'vidal_drugs.db'

        self.db_path = str(db_path)

        if not Path(self.db_path).exists():
            raise FileNotFoundError(
                f"База данных не найдена: {self.db_path}\n"
                "Запустите миграцию: python migrate_from_json.py"
            )

    @contextmanager
    def _get_connection(self):
        """Контекстный менеджер для подключения к БД."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.create_function("py_lower", 1, lambda s: s.lower() if s else s)
        try:
            yield conn
        finally:
            conn.close()

    def _execute_query(self, query: str, params: Tuple = ()) -> List[Dict]:
        """
        Выполнить SQL запрос и вернуть результат как список словарей.

        Args:
            query: SQL запрос
            params: Параметры для подстановки (для защиты от SQL injection)

        Returns:
            Список словарей с результатами запроса
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]

    def _execute_one(self, query: str, params: Tuple = ()) -> Optional[Dict]:
        """
        Выполнить запрос и вернуть одну запись.

        Args:
            query: SQL запрос
            params: Параметры запроса

        Returns:
            Словарь с результатом или None
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            row = cursor.fetchone()
            return dict(row) if row else None

    # =========================================================================
    # ПОИСК ПРЕПАРАТОВ
    # =========================================================================

    def search(self, query: str, limit: int = 20) -> List[Dict]:
        """
        Полнотекстовый поиск препаратов.

        Args:
            query: Поисковый запрос (например, "кашель", "грипп OR ОРВИ")
            limit: Максимальное количество результатов

        Returns:
            Список препаратов с полями: id, name, description, rank
        """
        sql = """
            SELECT d.id, d.name, d.description, d.prescription_status, rank
            FROM drugs_fts
            JOIN drugs d ON drugs_fts.rowid = d.id
            WHERE drugs_fts MATCH ?
            ORDER BY rank
            LIMIT ?
        """
        return self._execute_query(sql, (query, limit))

    def search_by_name(self, name: str, limit: int = 20) -> List[Dict]:
        """
        Поиск препаратов по названию (LIKE поиск).

        Args:
            name: Часть названия препарата
            limit: Максимальное количество результатов

        Returns:
            Список препаратов
        """
        sql = """
            SELECT id, name, description, prescription_status
            FROM drugs
            WHERE name LIKE ?
            ORDER BY name
            LIMIT ?
        """
        return self._execute_query(sql, (f'%{name}%', limit))

    def get_by_ids(self, drug_ids: List[int]) -> Dict[int, Dict]:
        """Получить препараты по списку ID одним запросом."""
        if not drug_ids:
            return {}
        placeholders = ','.join('?' * len(drug_ids))
        sql = f"SELECT * FROM v_drugs_full WHERE id IN ({placeholders})"
        rows = self._execute_query(sql, tuple(drug_ids))
        return {row['id']: row for row in rows}

    def get_by_id(self, drug_id: int) -> Optional[Dict]:
        """
        Получить препарат по ID.

        Args:
            drug_id: ID препарата

        Returns:
            Словарь с информацией о препарате или None
        """
        sql = "SELECT * FROM v_drugs_full WHERE id = ?"
        return self._execute_one(sql, (drug_id,))

    def get_by_slug(self, slug: str) -> Optional[Dict]:
        """
        Получить препарат по slug.

        Args:
            slug: Уникальный идентификатор препарата

        Returns:
            Словарь с информацией о препарате или None
        """
        sql = "SELECT * FROM v_drugs_full WHERE slug = ?"
        return self._execute_one(sql, (slug,))

    # =========================================================================
    # ПОИСК ПО АКТИВНЫМ ВЕЩЕСТВАМ
    # =========================================================================

    def find_by_substance(self, substance: str, limit: int = 20) -> List[Dict]:
        """
        Найти препараты с конкретным активным веществом.

        Args:
            substance: Название активного вещества
            limit: Максимальное количество результатов

        Returns:
            Список препаратов
        """
        sql = """
            SELECT d.id, d.name, d.prescription_status, asub.substance_name
            FROM drugs d
            JOIN drug_active_substances das ON d.id = das.drug_id
            JOIN active_substances asub ON das.substance_id = asub.id
            WHERE asub.substance_name = ?
            ORDER BY d.name
            LIMIT ?
        """
        return self._execute_query(sql, (substance, limit))

    def get_substances_for_drug(self, drug_id: int) -> List[str]:
        """
        Получить список активных веществ для препарата.

        Args:
            drug_id: ID препарата

        Returns:
            Список названий активных веществ
        """
        sql = """
            SELECT asub.substance_name
            FROM drug_active_substances das
            JOIN active_substances asub ON das.substance_id = asub.id
            WHERE das.drug_id = ?
            ORDER BY asub.substance_name
        """
        results = self._execute_query(sql, (drug_id,))
        return [r['substance_name'] for r in results]

    # =========================================================================
    # ПОИСК ПО ПОКАЗАНИЯМ
    # =========================================================================

    def find_by_indication(self, indication: str, limit: int = 20) -> List[Dict]:
        """
        Найти препараты с конкретным показанием к применению.

        Args:
            indication: Ключевое слово в показании (например, "кашель")
            limit: Максимальное количество результатов

        Returns:
            Список препаратов
        """
        sql = """
            SELECT DISTINCT d.id, d.name, d.prescription_status, ind.indication_text
            FROM drugs d
            JOIN drug_indications di ON d.id = di.drug_id
            JOIN indications ind ON di.indication_id = ind.id
            WHERE ind.indication_text LIKE ?
            ORDER BY d.name
            LIMIT ?
        """
        return self._execute_query(sql, (f'%{indication}%', limit))

    def get_indications_for_drug(self, drug_id: int) -> List[str]:
        """
        Получить все показания для препарата.

        Args:
            drug_id: ID препарата

        Returns:
            Список показаний к применению
        """
        sql = """
            SELECT ind.indication_text
            FROM drug_indications di
            JOIN indications ind ON di.indication_id = ind.id
            WHERE di.drug_id = ?
        """
        results = self._execute_query(sql, (drug_id,))
        return [r['indication_text'] for r in results]

    # =========================================================================
    # РАБОТА С АНАЛОГАМИ
    # =========================================================================

    def get_analogs(self, drug_id: int) -> List[str]:
        """
        Получить список аналогов препарата.

        Args:
            drug_id: ID препарата

        Returns:
            Список названий аналогов
        """
        sql = """
            SELECT analog_name
            FROM analogs
            WHERE drug_id = ?
            ORDER BY analog_name
        """
        results = self._execute_query(sql, (drug_id,))
        return [r['analog_name'] for r in results]

    # =========================================================================
    # МКБ-10 / НОЗОЛОГИИ
    # =========================================================================

    def get_drugs_by_icd(self, icd_code: str, limit: int = 100) -> List[Dict]:
        """Препараты, показанные при данном МКБ-10 коде."""
        sql = """
            SELECT DISTINCT d.id, d.name, d.atc_code, d.molecule,
                            d.prescription_status, dn.icd_name
            FROM drugs d
            JOIN drug_nosologies dn ON dn.drug_id = d.id
            WHERE dn.icd_code = ?
            ORDER BY CASE WHEN d.molecule IS NULL THEN 1 ELSE 0 END, d.molecule, d.name
            LIMIT ?
        """
        return self._execute_query(sql, (icd_code, limit))

    def get_nosologies_for_drug(self, drug_id: int) -> List[Dict]:
        """МКБ-10 коды для препарата."""
        sql = """
            SELECT icd_code, icd_name
            FROM drug_nosologies
            WHERE drug_id = ?
            ORDER BY icd_code
        """
        return self._execute_query(sql, (drug_id,))

    # =========================================================================
    # ATX-ИЕРАРХИЯ
    # =========================================================================

    def get_atc_class_drugs(self, atc_prefix: str, limit: int = 200) -> List[Dict]:
        """Все препараты под ATX-кодом (точное совпадение или префикс).

        get_atc_class_drugs('N02BE')  — все парацетамолы
        get_atc_class_drugs('J05')    — все противовирусные
        """
        sql = """
            SELECT id, name, atc_code, molecule, prescription_status
            FROM drugs
            WHERE atc_code = ? OR atc_code LIKE ?
            ORDER BY atc_code, name
            LIMIT ?
        """
        return self._execute_query(sql, (atc_prefix, atc_prefix + '%', limit))

    def get_atc_node(self, atc_code: str) -> Optional[Dict]:
        """Узел ATX-иерархии по коду."""
        return self._execute_one(
            "SELECT code, name, parent_code, level FROM therapeutic_categories WHERE code = ?",
            (atc_code,),
        )

    def get_atc_children(self, parent_code: str) -> List[Dict]:
        """Дочерние узлы ATX-иерархии."""
        sql = """
            SELECT code, name, parent_code, level
            FROM therapeutic_categories
            WHERE parent_code = ?
            ORDER BY code
        """
        return self._execute_query(sql, (parent_code,))

    # =========================================================================
    # МНН (МОЛЕКУЛЫ)
    # =========================================================================

    def get_molecule_drugs(self, molecule: str, limit: int = 100) -> List[Dict]:
        """Все торговые названия под одним МНН."""
        sql = """
            SELECT id, name, atc_code, prescription_status
            FROM drugs
            WHERE molecule = ?
            ORDER BY name
            LIMIT ?
        """
        return self._execute_query(sql, (molecule, limit))

    # =========================================================================
    # КФГ / ФТГ
    # =========================================================================

    def get_kfg_drugs(self, group_id: int, limit: int = 200) -> List[Dict]:
        """Препараты по ID клинико-фармакологической группы."""
        sql = """
            SELECT d.id, d.name, d.atc_code, d.molecule, d.prescription_status,
                   cpg.name AS kfg_name
            FROM drugs d
            JOIN clinic_pharm_groups cpg ON cpg.id = d.clinic_pharm_group_id
            WHERE d.clinic_pharm_group_id = ?
            ORDER BY d.name
            LIMIT ?
        """
        return self._execute_query(sql, (group_id, limit))

    def get_ftg_drugs(self, group_id: int, limit: int = 200) -> List[Dict]:
        """Препараты по ID фармако-терапевтической группы."""
        sql = """
            SELECT d.id, d.name, d.atc_code, d.molecule, d.prescription_status,
                   ptg.name AS ftg_name
            FROM drugs d
            JOIN pharm_ther_groups ptg ON ptg.id = d.pharm_ther_group_id
            WHERE d.pharm_ther_group_id = ?
            ORDER BY d.name
            LIMIT ?
        """
        return self._execute_query(sql, (group_id, limit))

    # =========================================================================
    # ФИЛЬТРАЦИЯ ПО ПРОТИВОПОКАЗАНИЯМ
    # =========================================================================

    _ALLOWED_FLAG_COLUMNS = frozenset({"children_status", "pregnancy_status"})

    def _filter_by_flag(self, drugs: List[Dict], flag_column: str) -> List[Dict]:
        if flag_column not in self._ALLOWED_FLAG_COLUMNS:
            raise ValueError(f"Invalid flag column: {flag_column}")
        if not drugs:
            return []
        drug_ids = [d['id'] for d in drugs]
        placeholders = ','.join('?' * len(drug_ids))
        sql = f"""
            SELECT d.*
            FROM drugs d
            LEFT JOIN drug_flags df ON d.id = df.drug_id
            WHERE d.id IN ({placeholders})
              AND (df.{flag_column} IS NULL OR df.{flag_column} != 'contraindicated')
        """
        return self._execute_query(sql, tuple(drug_ids))

    def filter_safe_for_children(self, drugs: List[Dict]) -> List[Dict]:
        """Отфильтровать препараты, безопасные для детей."""
        return self._filter_by_flag(drugs, "children_status")

    def filter_safe_for_pregnancy(self, drugs: List[Dict]) -> List[Dict]:
        """Отфильтровать препараты, безопасные при беременности."""
        return self._filter_by_flag(drugs, "pregnancy_status")

    def filter_otc(self, drugs: List[Dict]) -> List[Dict]:
        """
        Отфильтровать только безрецептурные препараты (OTC).

        Args:
            drugs: Список препаратов с полем 'id'

        Returns:
            Отфильтрованный список препаратов
        """
        if not drugs:
            return []

        drug_ids = [d['id'] for d in drugs]
        placeholders = ','.join('?' * len(drug_ids))

        sql = f"""
            SELECT *
            FROM drugs
            WHERE id IN ({placeholders})
              AND (prescription_status NOT LIKE '%по рецепту%'
                   OR prescription_status IS NULL)
        """

        return self._execute_query(sql, tuple(drug_ids))

    # =========================================================================
    # ОБСЛУЖИВАНИЕ FTS5
    # =========================================================================

    def rebuild_fts_index(self):
        """
        Перестроить FTS5-индекс из таблицы drugs.

        Необходимо вызывать после массовой миграции данных, если триггеры
        не были активны во время вставки.
        """
        with self._get_connection() as conn:
            conn.execute("INSERT INTO drugs_fts(drugs_fts) VALUES('rebuild')")
            conn.commit()

    def get_fts_count(self) -> int:
        """Проверить количество записей в FTS5-индексе."""
        result = self._execute_one("SELECT COUNT(*) as cnt FROM drugs_fts")
        return result['cnt'] if result else 0

    # =========================================================================
    # СТАТИСТИКА
    # =========================================================================

    def get_stats(self) -> Dict[str, int]:
        """
        Получить общую статистику по базе данных.

        Returns:
            Словарь со статистикой
        """
        results = self._execute_query("SELECT * FROM v_database_stats")
        return {row['metric']: row['count'] for row in results}

    def get_all_drugs(self) -> List[Dict]:
        """Получить все препараты из базы данных с KG-полями для FAISS-индексации."""
        sql = """
            SELECT
                d.id,
                d.name,
                d.description,
                d.pharmacological_action,
                d.prescription_status,
                d.molecule,
                d.indications,
                d.contraindications,
                d.clinic_pharm_group,
                f.pregnancy_status,
                f.lactation_status,
                f.children_status,
                f.elderly_status,
                f.liver_status,
                f.kidney_status
            FROM drugs d
            LEFT JOIN drug_flags f ON f.drug_id = d.id
        """
        return self._execute_query(sql)

    def get_top_substances(self, limit: int = 10) -> List[Dict]:
        """
        Получить топ активных веществ по количеству препаратов.

        Args:
            limit: Количество веществ в топе

        Returns:
            Список словарей с полями: substance_name, drug_count
        """
        sql = """
            SELECT asub.substance_name, COUNT(*) as drug_count
            FROM drug_active_substances das
            JOIN active_substances asub ON das.substance_id = asub.id
            GROUP BY asub.substance_name
            ORDER BY drug_count DESC
            LIMIT ?
        """
        return self._execute_query(sql, (limit,))

    def get_top_indications(self, limit: int = 10) -> List[Dict]:
        """
        Получить топ показаний по количеству препаратов.

        Args:
            limit: Количество показаний в топе

        Returns:
            Список словарей с полями: indication_text, drug_count
        """
        sql = """
            SELECT ind.indication_text, COUNT(*) as drug_count
            FROM drug_indications di
            JOIN indications ind ON di.indication_id = ind.id
            GROUP BY ind.indication_text
            ORDER BY drug_count DESC
            LIMIT ?
        """
        return self._execute_query(sql, (limit,))

    # =========================================================================
    # КОМПЛЕКСНЫЕ ЗАПРОСЫ
    # =========================================================================

    def find_for_symptoms(
        self,
        symptoms: List[str],
        safe_for_children: bool = False,
        safe_for_pregnancy: bool = False,
        otc_only: bool = False,
        limit: int = 20
    ) -> List[Dict]:
        """
        Найти препараты для списка симптомов с применением фильтров.

        Args:
            symptoms: Список симптомов/показаний
            safe_for_children: Фильтр безопасности для детей
            safe_for_pregnancy: Фильтр безопасности при беременности
            otc_only: Только безрецептурные препараты
            limit: Максимальное количество результатов

        Returns:
            Список препаратов с релевантностью
        """
        # Формируем FTS запрос
        fts_query = ' OR '.join(symptoms)

        # Базовый запрос
        sql = """
            SELECT d.id, d.name, d.description, d.prescription_status, rank
            FROM drugs_fts
            JOIN drugs d ON drugs_fts.rowid = d.id
            LEFT JOIN drug_flags df ON d.id = df.drug_id
            WHERE drugs_fts MATCH ?
        """

        # Добавляем фильтры
        conditions = []

        if safe_for_children:
            conditions.append("(df.children IS NULL OR df.children NOT LIKE '%Противопоказан%')")

        if safe_for_pregnancy:
            conditions.append("(df.pregnancy IS NULL OR df.pregnancy NOT LIKE '%Противопоказан%')")

        if otc_only:
            conditions.append("(d.prescription_status NOT LIKE '%по рецепту%' OR d.prescription_status IS NULL)")

        if conditions:
            sql += " AND " + " AND ".join(conditions)

        sql += " ORDER BY rank LIMIT ?"

        return self._execute_query(sql, (fts_query, limit))

    # =========================================================================
    # ПРОТИВОПОКАЗАНИЯ
    # =========================================================================

    def get_contraindications_for_drug(self, drug_id: int) -> List[Dict]:
        """
        Получить противопоказания для препарата.

        Args:
            drug_id: ID препарата

        Returns:
            Список словарей с полями: text, category, severity
        """
        sql = """
            SELECT c.contraindication_text as text, c.category, dc.severity
            FROM drug_contraindications dc
            JOIN contraindications c ON dc.contraindication_id = c.id
            WHERE dc.drug_id = ?
            ORDER BY
                CASE dc.severity
                    WHEN 'high' THEN 1
                    WHEN 'medium' THEN 2
                    WHEN 'low' THEN 3
                    ELSE 4
                END
        """
        return self._execute_query(sql, (drug_id,))

    def find_drugs_contraindicated_for(
        self,
        keywords: List[str],
        drug_ids: Optional[List[int]] = None
    ) -> List[Dict]:
        """
        Найти препараты с противопоказаниями, содержащими ключевые слова.

        Args:
            keywords: Ключевые слова (например, ["беременность", "лактация"])
            drug_ids: Ограничить поиск этими ID (опционально)

        Returns:
            Список словарей с полями: drug_id, drug_name, text, severity
        """
        conditions = " OR ".join(
            "c.contraindication_text LIKE ?" for _ in keywords
        )
        params = [f"%{kw}%" for kw in keywords]

        sql = f"""
            SELECT DISTINCT d.id as drug_id, d.name as drug_name,
                   c.contraindication_text as text, dc.severity
            FROM drug_contraindications dc
            JOIN contraindications c ON dc.contraindication_id = c.id
            JOIN drugs d ON dc.drug_id = d.id
            WHERE ({conditions})
        """

        if drug_ids:
            placeholders = ','.join('?' * len(drug_ids))
            sql += f" AND d.id IN ({placeholders})"
            params.extend(drug_ids)

        sql += " ORDER BY d.name"
        return self._execute_query(sql, tuple(params))

    # =========================================================================
    # ДОЗИРОВКИ
    # =========================================================================

    def get_dosages_for_drug(self, drug_id: int) -> List[Dict]:
        """
        Получить дозировки для препарата.

        Args:
            drug_id: ID препарата

        Returns:
            Список словарей с полями: population, route, single_dose,
            frequency, max_daily_dose, duration, special_instructions, raw_text
        """
        sql = """
            SELECT population, route, single_dose, frequency,
                   max_daily_dose, duration, special_instructions, raw_text
            FROM dosages
            WHERE drug_id = ?
            ORDER BY
                CASE population
                    WHEN 'adults' THEN 1
                    WHEN 'elderly' THEN 2
                    WHEN 'children_12_plus' THEN 3
                    WHEN 'children_6_12' THEN 4
                    WHEN 'children' THEN 5
                    WHEN 'children_under_6' THEN 6
                    ELSE 7
                END
        """
        return self._execute_query(sql, (drug_id,))

    # =========================================================================
    # ПОЛНАЯ ИНФОРМАЦИЯ
    # =========================================================================

    def get_drug_full_info(self, drug_id: int) -> Optional[Dict]:
        """
        Получить полную информацию о препарате со всеми связанными данными.

        Args:
            drug_id: ID препарата

        Returns:
            Словарь с полной информацией о препарате
        """
        drug = self.get_by_id(drug_id)
        if not drug:
            return None

        # Добавляем связанные данные
        drug['active_substances'] = self.get_substances_for_drug(drug_id)
        drug['indications'] = self.get_indications_for_drug(drug_id)
        drug['analogs'] = self.get_analogs(drug_id)
        drug['contraindications'] = self.get_contraindications_for_drug(drug_id)
        drug['dosages'] = self.get_dosages_for_drug(drug_id)
        drug['prices'] = self.get_prices_for_drug(drug_id)

        return drug

    # =========================================================================
    # ЦЕНЫ (eapteka.ru)
    # =========================================================================

    def get_prices_for_drug(self, drug_id: int) -> List[Dict]:
        """Получить все связанные товары eapteka для препарата Vidal."""
        sql = """
            SELECT ep.id, ep.name, ep.price, ep.discount_price,
                   ep.in_stock, ep.stock_quantity, ep.shelf_life,
                   ep.brand, ep.manufacturer, ep.eapteka_url,
                   dp.match_score
            FROM drug_prices dp
            JOIN eapteka_products ep ON ep.id = dp.eapteka_product_id
            WHERE dp.drug_id = ?
            ORDER BY ep.price ASC
        """
        return self._execute_query(sql, (drug_id,))

    def search_with_prices(self, query: str, limit: int = 20) -> List[Dict]:
        """
        Поиск препаратов Vidal с ценами из eapteka.
        Возвращает препараты с мин/макс ценой и кол-вом доступных SKU.
        """
        sql = """
            SELECT d.id, d.name, d.slug, d.release_form, d.prescription_status,
                   MIN(ep.price) as min_price,
                   MAX(ep.price) as max_price,
                   COUNT(ep.id) as sku_count,
                   SUM(ep.in_stock) as in_stock_count
            FROM drugs_fts fts
            JOIN drugs d ON d.id = fts.rowid
            LEFT JOIN drug_prices dp ON dp.drug_id = d.id
            LEFT JOIN eapteka_products ep ON ep.id = dp.eapteka_product_id
            WHERE drugs_fts MATCH ?
            GROUP BY d.id
            ORDER BY rank
            LIMIT ?
        """
        return self._execute_query(sql, (query, limit))

    def search_eapteka_products(self, query: str, limit: int = 20) -> List[Dict]:
        """Поиск напрямую по таблице eapteka_products (LIKE, case-insensitive)."""
        sql = """
            SELECT id, eapteka_id, name, price, discount_price,
                   in_stock, stock_quantity, shelf_life, category,
                   prescription_type, brand, manufacturer, country,
                   eapteka_url
            FROM eapteka_products
            WHERE py_lower(name) LIKE py_lower(?)
            ORDER BY
                CASE WHEN in_stock = 1 THEN 0 ELSE 1 END,
                price ASC
            LIMIT ?
        """
        return self._execute_query(sql, (f"%{query}%", limit))

    def get_price_stats(self) -> Dict:
        """Статистика по ценам eapteka."""
        sql = """
            SELECT
                COUNT(*) as total_products,
                SUM(CASE WHEN prescription_type = 'no_recipe' THEN 1 ELSE 0 END) as otc_count,
                ROUND(AVG(CASE WHEN price > 0 THEN price END), 2) as avg_price,
                MIN(CASE WHEN price > 0 THEN price END) as min_price,
                MAX(price) as max_price
            FROM eapteka_products
        """
        rows = self._execute_query(sql)
        return rows[0] if rows else {}


# =============================================================================
# ПРИМЕР ИСПОЛЬЗОВАНИЯ
# =============================================================================

if __name__ == '__main__':
    # Инициализация
    db = VidalDB()

    # Простой поиск
    print("=== Поиск препаратов от кашля ===")
    drugs = db.search("кашель", limit=5)
    for drug in drugs:
        print(f"- {drug['name']}: {drug['description'][:100]}...")

    print("\n=== Поиск по активному веществу ===")
    drugs = db.find_by_substance("Амброксол", limit=5)
    for drug in drugs:
        print(f"- {drug['name']} ({drug['prescription_status']})")

    print("\n=== Комплексный поиск ===")
    drugs = db.find_for_symptoms(
        symptoms=["грипп", "ОРВИ", "простуда"],
        safe_for_children=True,
        otc_only=True,
        limit=5
    )
    for drug in drugs:
        print(f"- {drug['name']}")

    print("\n=== Статистика БД ===")
    stats = db.get_stats()
    for metric, count in stats.items():
        print(f"{metric}: {count:,}")

    print("\n=== Топ-5 активных веществ ===")
    top_substances = db.get_top_substances(limit=5)
    for item in top_substances:
        print(f"- {item['substance_name']}: {item['drug_count']} препаратов")
