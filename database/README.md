# База данных препаратов Vidal

Локальная SQLite база данных с полной информацией о лекарственных препаратах из справочника Vidal.

## Общая информация

- **Источник данных:** vidal_full_dataset_v2.json (парсинг с vidal.ru, без страниц фирм)
- **Тип БД:** SQLite 3
- **Размер:** ~100 MB
- **Кодировка:** UTF-8
- **Создано:** 2025-12-12
- **Обновлено:** 2025-12-12 (v2 - удалены страницы фирм-производителей)

## Статистика

| Метрика | Значение |
|---------|----------|
| Всего препаратов | 11,500 |
| Уникальных активных веществ | 6,285 |
| Уникальных показаний к применению | 12,212 |
| Препаратов с рецептом | 11,417 |
| Препаратов с аналогами | 9,805 |

**Примечание:** Из исходного датасета (13,854 записей) были удалены 2,354 страницы фирм-производителей и компаний:
- 2,214 страниц `/firm/...` (например, https://www.vidal.ru/drugs/firm/7669)
- 140 страниц `/company/...` (например, https://www.vidal.ru/drugs/company/12)

Оставлены только препараты и их характеристики.

## Структура базы данных

### Основные таблицы

#### `drugs` - Препараты
Основная таблица с информацией о препаратах.

| Поле | Тип | Описание |
|------|-----|----------|
| id | INTEGER | Первичный ключ (автоинкремент) |
| slug | TEXT | Уникальный идентификатор (URL slug) |
| name | TEXT | Название препарата |
| category | TEXT | Категория |
| url | TEXT | Ссылка на vidal.ru |
| title | TEXT | Полное название |
| description | TEXT | Описание препарата |
| release_form | TEXT | Форма выпуска |
| composition | TEXT | Состав |
| pharmacological_action | TEXT | Фармакологическое действие |
| prescription_status | TEXT | Статус отпуска (рецепт/без рецепта) |
| registration_number | TEXT | Регистрационный номер |
| registration_date | TEXT | Дата регистрации |
| registration_status | TEXT | Статус регистрации |
| previous_registration | TEXT | Предыдущий номер регистрации |
| created_at | TIMESTAMP | Дата создания записи |
| updated_at | TIMESTAMP | Дата обновления записи |

**Индексы:**
- `idx_drugs_name` на поле `name`
- `idx_drugs_slug` на поле `slug`
- `idx_drugs_category` на поле `category`

---

#### `indications` - Показания к применению
Справочник показаний к применению.

| Поле | Тип | Описание |
|------|-----|----------|
| id | INTEGER | Первичный ключ |
| indication_text | TEXT | Текст показания (уникальный) |

---

#### `drug_indications` - Связь препаратов и показаний
Many-to-many связь между препаратами и показаниями.

| Поле | Тип | Описание |
|------|-----|----------|
| drug_id | INTEGER | ID препарата (FK → drugs.id) |
| indication_id | INTEGER | ID показания (FK → indications.id) |

**Составной первичный ключ:** (drug_id, indication_id)

---

#### `active_substances` - Активные вещества
Справочник активных веществ.

| Поле | Тип | Описание |
|------|-----|----------|
| id | INTEGER | Первичный ключ |
| substance_name | TEXT | Название вещества (уникальное) |

---

#### `drug_active_substances` - Связь препаратов и активных веществ
Many-to-many связь.

| Поле | Тип | Описание |
|------|-----|----------|
| drug_id | INTEGER | ID препарата (FK → drugs.id) |
| substance_id | INTEGER | ID вещества (FK → active_substances.id) |

**Составной первичный ключ:** (drug_id, substance_id)

---

#### `dosage_forms` - Формы дозировки
Справочник форм дозировки.

| Поле | Тип | Описание |
|------|-----|----------|
| id | INTEGER | Первичный ключ |
| form_text | TEXT | Текст формы дозировки (уникальный) |

---

#### `drug_dosage_forms` - Связь препаратов и форм дозировки
Many-to-many связь.

| Поле | Тип | Описание |
|------|-----|----------|
| drug_id | INTEGER | ID препарата (FK → drugs.id) |
| form_id | INTEGER | ID формы дозировки (FK → dosage_forms.id) |

**Составной первичный ключ:** (drug_id, form_id)

---

#### `analogs` - Аналоги препаратов
One-to-many связь (один препарат → много аналогов).

| Поле | Тип | Описание |
|------|-----|----------|
| id | INTEGER | Первичный ключ |
| drug_id | INTEGER | ID препарата (FK → drugs.id) |
| analog_name | TEXT | Название аналога |

---

#### `drug_flags` - Флаги препаратов
Дополнительная информация о применении и хранении.

| Поле | Тип | Описание |
|------|-----|----------|
| drug_id | INTEGER | ID препарата (PK, FK → drugs.id) |
| pregnancy | TEXT | Применение при беременности |
| lactation | TEXT | Применение при лактации |
| liver | TEXT | Применение при заболеваниях печени |
| kidney | TEXT | Применение при заболеваниях почек |
| children | TEXT | Применение у детей |
| elderly | TEXT | Применение у пожилых |
| alcohol | TEXT | Взаимодействие с алкоголем |
| driving | TEXT | Влияние на управление транспортом |
| storage | TEXT | Условия хранения |

---

### Полнотекстовый поиск

#### `drugs_fts` - FTS5 индекс
Виртуальная таблица для полнотекстового поиска по препаратам.

**Индексируемые поля:**
- `name` - название
- `title` - полное название
- `description` - описание

**Автоматическая синхронизация:** триггеры на INSERT/UPDATE/DELETE в таблице `drugs`

---

### Представления (Views)

#### `v_drugs_full`
Полная информация о препарате включая флаги.

```sql
SELECT * FROM v_drugs_full WHERE name LIKE 'Амброксол%' LIMIT 1;
```

---

#### `v_drugs_with_substances`
Препараты с агрегированными активными веществами (через GROUP_CONCAT).

```sql
SELECT id, name, active_substances
FROM v_drugs_with_substances
WHERE name = 'Аспирин';
```

---

#### `v_drugs_with_indications`
Препараты с агрегированными показаниями к применению.

```sql
SELECT id, name, indications
FROM v_drugs_with_indications
WHERE slug = 'aspirin';
```

---

#### `v_database_stats`
Общая статистика по базе данных.

```sql
SELECT * FROM v_database_stats;
```

---

## Примеры использования

### Поиск препаратов

```sql
-- Поиск по названию
SELECT id, name, description
FROM drugs
WHERE name LIKE '%Амброксол%';

-- Полнотекстовый поиск
SELECT rowid, name, title
FROM drugs_fts
WHERE drugs_fts MATCH 'кашель';

-- Поиск с рангом релевантности
SELECT d.name, d.description, rank
FROM drugs_fts
JOIN drugs d ON drugs_fts.rowid = d.id
WHERE drugs_fts MATCH 'грипп OR ОРВИ'
ORDER BY rank
LIMIT 10;
```

### Фильтрация по активному веществу

```sql
SELECT d.name, d.prescription_status, asub.substance_name
FROM drugs d
JOIN drug_active_substances das ON d.id = das.drug_id
JOIN active_substances asub ON das.substance_id = asub.id
WHERE asub.substance_name = 'Амброксол'
ORDER BY d.name;
```

### Поиск по показаниям

```sql
SELECT d.name, d.pharmacological_action, ind.indication_text
FROM drugs d
JOIN drug_indications di ON d.id = di.drug_id
JOIN indications ind ON di.indication_id = ind.id
WHERE ind.indication_text LIKE '%кашель%'
LIMIT 20;
```

### Поиск аналогов

```sql
-- Найти все аналоги препарата
SELECT d.name AS drug_name, a.analog_name
FROM drugs d
JOIN analogs a ON d.id = a.drug_id
WHERE d.slug = 'ambroksol-10';
```

### Фильтрация по флагам

```sql
-- Препараты разрешённые для детей
SELECT d.name, df.children, df.storage
FROM drugs d
JOIN drug_flags df ON d.id = df.drug_id
WHERE df.children LIKE '%детей%';

-- Препараты противопоказанные при беременности
SELECT d.name, df.pregnancy
FROM drugs d
JOIN drug_flags df ON d.id = df.drug_id
WHERE df.pregnancy LIKE '%Противопоказан%';
```

### Статистика по препаратам

```sql
-- Топ-10 активных веществ по количеству препаратов
SELECT asub.substance_name, COUNT(*) as drug_count
FROM drug_active_substances das
JOIN active_substances asub ON das.substance_id = asub.id
GROUP BY asub.substance_name
ORDER BY drug_count DESC
LIMIT 10;

-- Препараты с наибольшим количеством показаний
SELECT d.name, COUNT(di.indication_id) as indication_count
FROM drugs d
JOIN drug_indications di ON d.id = di.drug_id
GROUP BY d.id, d.name
ORDER BY indication_count DESC
LIMIT 10;
```

---

## Работа с базой данных

### Подключение (Python)

```python
import sqlite3

# Подключение к БД
conn = sqlite3.connect('database/vidal_drugs.db')
cursor = conn.cursor()

# Запрос
cursor.execute("SELECT name, description FROM drugs WHERE slug = ?", ('aspirin',))
result = cursor.fetchone()

print(result)

# Закрытие соединения
conn.close()
```

### Подключение (командная строка)

```bash
# Открыть базу в интерактивном режиме
sqlite3 database/vidal_drugs.db

# Выполнить запрос
sqlite3 database/vidal_drugs.db "SELECT COUNT(*) FROM drugs;"

# Экспорт в CSV
sqlite3 database/vidal_drugs.db \
  -header -csv \
  "SELECT * FROM v_drugs_full LIMIT 100" > drugs_export.csv
```

---

## Миграция и обновление

### Первичное создание БД

```bash
cd database

# Используйте v2 датасет без страниц фирм (рекомендуется)
python3 migrate_from_json.py \
  --input ../scraper/vidal_full_dataset_v2.json \
  --verbose

# Или полный датасет (включая страницы фирм)
python3 migrate_from_json.py \
  --input ../scraper/vidal_full_dataset.json \
  --verbose
```

### Параметры скрипта миграции

```bash
python3 migrate_from_json.py \
  --input ../scraper/vidal_full_dataset_v2.json \
  --output vidal_drugs.db \
  --schema schema.sql \
  --skip-existing \
  --verbose
```

**Опции:**
- `--input PATH` - путь к JSON файлу с данными
- `--output PATH` - путь к создаваемой БД
- `--schema PATH` - путь к SQL схеме
- `--skip-existing` - пропускать существующие препараты (по slug)
- `-v, --verbose` - подробный вывод

### Обновление данных

```bash
# Обновление с пропуском существующих
python3 migrate_from_json.py \
  --input ../scraper/vidal_full_dataset_new.json \
  --skip-existing \
  --verbose

# Полная перезагрузка (удалить старую БД и создать заново)
rm vidal_drugs.db
python3 migrate_from_json.py --verbose
```

---

## Оптимизация и обслуживание

### Анализ БД

```sql
-- Размер таблиц
SELECT
  name,
  SUM(pgsize) / 1024.0 / 1024.0 AS size_mb
FROM dbstat
GROUP BY name
ORDER BY size_mb DESC;

-- Статистика индексов
PRAGMA index_list('drugs');
PRAGMA index_info('idx_drugs_name');
```

### Оптимизация

```sql
-- Пересборка FTS индекса
INSERT INTO drugs_fts(drugs_fts) VALUES('rebuild');

-- Оптимизация FTS
INSERT INTO drugs_fts(drugs_fts) VALUES('optimize');

-- VACUUM (сжатие БД)
VACUUM;

-- Обновление статистики
ANALYZE;
```

---

## Интеграция с проектом

### Использование в боте

```python
# virtual_patient_bot/database.py

import sqlite3
from typing import List, Dict, Optional

class VidalDatabase:
    """Обёртка для работы с БД препаратов."""

    def __init__(self, db_path: str = '../database/vidal_drugs.db'):
        self.db_path = db_path

    def search_drugs(self, query: str) -> List[Dict]:
        """Поиск препаратов по запросу."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute("""
            SELECT d.id, d.name, d.description
            FROM drugs_fts
            JOIN drugs d ON drugs_fts.rowid = d.id
            WHERE drugs_fts MATCH ?
            ORDER BY rank
            LIMIT 10
        """, (query,))

        results = [dict(row) for row in cursor.fetchall()]
        conn.close()

        return results

    def get_drug_by_substance(self, substance: str) -> List[Dict]:
        """Получить препараты по активному веществу."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute("""
            SELECT d.id, d.name, d.prescription_status
            FROM drugs d
            JOIN drug_active_substances das ON d.id = das.drug_id
            JOIN active_substances asub ON das.substance_id = asub.id
            WHERE asub.substance_name = ?
        """, (substance,))

        results = [dict(row) for row in cursor.fetchall()]
        conn.close()

        return results

    def get_drug_details(self, drug_id: int) -> Optional[Dict]:
        """Полная информация о препарате."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute("SELECT * FROM v_drugs_full WHERE id = ?", (drug_id,))
        result = cursor.fetchone()

        conn.close()

        return dict(result) if result else None
```

### Использование в logic слое

```python
# virtual_patient_bot/drug_selector.py

from database import VidalDatabase

class DrugSelector:
    def __init__(self):
        self.db = VidalDatabase()

    def find_drugs_for_symptoms(self, symptoms: List[str]) -> List[Dict]:
        """Поиск препаратов по симптомам."""
        query = ' OR '.join(symptoms)
        return self.db.search_drugs(query)

    def filter_by_contraindications(self, drugs: List[Dict],
                                   patient_profile: Dict) -> List[Dict]:
        """Фильтрация по противопоказаниям."""
        # Логика фильтрации на основе флагов из drug_flags
        # ...
        pass
```

---

## Структура файлов

```
database/
├── vidal_drugs.db          # SQLite база данных (101 MB)
├── schema.sql              # SQL схема БД
├── migrate_from_json.py    # Скрипт миграции
└── README.md               # Эта документация
```

---

## Версионирование

| Версия | Дата | Изменения |
|--------|------|-----------|
| 1.0 | 2025-12-12 | Первичное создание БД из vidal_full_dataset.json |

