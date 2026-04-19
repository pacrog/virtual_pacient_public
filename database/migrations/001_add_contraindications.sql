-- Migration: 001_add_contraindications.sql
-- Date: 2024-01-30
-- Description: Add contraindications tables for structured storage

-- ============================================================================
-- Таблица противопоказаний
-- ============================================================================

CREATE TABLE IF NOT EXISTS contraindications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    contraindication_text TEXT UNIQUE NOT NULL,
    category TEXT CHECK(category IN ('absolute', 'relative', 'caution', 'unknown'))
        DEFAULT 'unknown',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_contraindications_category
    ON contraindications(category);

-- ============================================================================
-- Связь препаратов и противопоказаний (many-to-many)
-- ============================================================================

CREATE TABLE IF NOT EXISTS drug_contraindications (
    drug_id INTEGER NOT NULL,
    contraindication_id INTEGER NOT NULL,
    severity TEXT CHECK(severity IN ('high', 'medium', 'low', 'unknown'))
        DEFAULT 'unknown',
    notes TEXT,  -- Дополнительная информация (дозировки, условия и т.д.)
    PRIMARY KEY (drug_id, contraindication_id),
    FOREIGN KEY (drug_id) REFERENCES drugs(id) ON DELETE CASCADE,
    FOREIGN KEY (contraindication_id) REFERENCES contraindications(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_drug_contraindications_drug
    ON drug_contraindications(drug_id);

CREATE INDEX IF NOT EXISTS idx_drug_contraindications_contra
    ON drug_contraindications(contraindication_id);

CREATE INDEX IF NOT EXISTS idx_drug_contraindications_severity
    ON drug_contraindications(severity);

-- ============================================================================
-- View для удобного доступа
-- ============================================================================

CREATE VIEW IF NOT EXISTS v_drugs_with_contraindications AS
SELECT
    d.id as drug_id,
    d.name as drug_name,
    d.slug,
    GROUP_CONCAT(c.contraindication_text, ' | ') as contraindications,
    GROUP_CONCAT(dc.severity, ',') as severities,
    COUNT(dc.contraindication_id) as contraindication_count
FROM drugs d
LEFT JOIN drug_contraindications dc ON d.id = dc.drug_id
LEFT JOIN contraindications c ON dc.contraindication_id = c.id
GROUP BY d.id, d.name, d.slug;

-- ============================================================================
-- Rollback script (закомментирован)
-- ============================================================================

/*
-- Для отката миграции выполните:

DROP VIEW IF EXISTS v_drugs_with_contraindications;
DROP INDEX IF EXISTS idx_drug_contraindications_severity;
DROP INDEX IF EXISTS idx_drug_contraindications_contra;
DROP INDEX IF EXISTS idx_drug_contraindications_drug;
DROP TABLE IF EXISTS drug_contraindications;
DROP INDEX IF EXISTS idx_contraindications_category;
DROP TABLE IF EXISTS contraindications;
*/

-- ============================================================================
-- Validation queries
-- ============================================================================

/*
-- После применения миграции выполните для проверки:

-- 1. Проверка что таблицы созданы
SELECT name FROM sqlite_master
WHERE type='table'
AND name IN ('contraindications', 'drug_contraindications');

-- 2. Проверка индексов
SELECT name FROM sqlite_master
WHERE type='index'
AND name LIKE 'idx_%contraind%';

-- 3. Проверка view
SELECT name FROM sqlite_master
WHERE type='view'
AND name = 'v_drugs_with_contraindications';
*/
