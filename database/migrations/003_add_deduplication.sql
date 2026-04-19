-- Migration: 003_add_deduplication.sql
-- Date: 2024-01-30
-- Description: Add deduplication fields to drugs table

-- ============================================================================
-- Добавление полей для дедупликации
-- ============================================================================

-- Флаг канонической записи (основной препарат в группе дубликатов)
ALTER TABLE drugs ADD COLUMN is_canonical BOOLEAN DEFAULT 1;

-- Ссылка на каноническую запись (для дубликатов)
ALTER TABLE drugs ADD COLUMN canonical_drug_id INTEGER
    REFERENCES drugs(id) ON DELETE SET NULL;

-- Создать индексы
CREATE INDEX IF NOT EXISTS idx_drugs_is_canonical
    ON drugs(is_canonical);

CREATE INDEX IF NOT EXISTS idx_drugs_canonical_drug_id
    ON drugs(canonical_drug_id);

-- ============================================================================
-- View для поиска дубликатов
-- ============================================================================

CREATE VIEW IF NOT EXISTS v_duplicate_groups AS
SELECT
    name,
    COUNT(*) as total_count,
    SUM(CASE WHEN is_canonical = 1 THEN 1 ELSE 0 END) as canonical_count,
    SUM(CASE WHEN is_canonical = 0 THEN 1 ELSE 0 END) as duplicate_count,
    GROUP_CONCAT(id, ',') as all_ids,
    MIN(id) as canonical_id
FROM drugs
GROUP BY name
HAVING total_count > 1
ORDER BY total_count DESC;

-- ============================================================================
-- View для канонических препаратов
-- ============================================================================

CREATE VIEW IF NOT EXISTS v_canonical_drugs AS
SELECT
    d.*
FROM drugs d
WHERE d.is_canonical = 1
ORDER BY d.name;

-- ============================================================================
-- Rollback script (закомментирован)
-- ============================================================================

/*
-- Для отката миграции выполните:

DROP VIEW IF EXISTS v_canonical_drugs;
DROP VIEW IF EXISTS v_duplicate_groups;
DROP INDEX IF EXISTS idx_drugs_canonical_drug_id;
DROP INDEX IF EXISTS idx_drugs_is_canonical;

-- SQLite не поддерживает DROP COLUMN, нужно пересоздать таблицу:
-- ALTER TABLE drugs DROP COLUMN canonical_drug_id;
-- ALTER TABLE drugs DROP COLUMN is_canonical;
*/

-- ============================================================================
-- Validation queries
-- ============================================================================

/*
-- После применения миграции выполните для проверки:

-- 1. Проверка новых полей
PRAGMA table_info(drugs);
-- Должны быть: is_canonical, canonical_drug_id

-- 2. Проверка что все записи по умолчанию canonical
SELECT COUNT(*) FROM drugs WHERE is_canonical = 1;
-- Ожидается: 11,500 (все препараты)

-- 3. Проверка view
SELECT * FROM v_duplicate_groups LIMIT 10;
-- Должны показаться группы дубликатов
*/
