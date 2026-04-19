-- Migration: 005_update_atc_classification.sql
-- Date: 2026-03-20
-- Description: Add pharmacological group columns, clear heuristic classification data,
--              prepare therapeutic_categories for real ATC hierarchy from vidal.ru

-- ============================================================================
-- Dobavlenie novyh polej dlya farmakologicheskih grupp
-- ============================================================================

ALTER TABLE drugs ADD COLUMN clinic_pharm_group TEXT;
ALTER TABLE drugs ADD COLUMN pharm_ther_group TEXT;

CREATE INDEX IF NOT EXISTS idx_drugs_clinic_pharm_group
    ON drugs(clinic_pharm_group);

CREATE INDEX IF NOT EXISTS idx_drugs_pharm_ther_group
    ON drugs(pharm_ther_group);

-- ============================================================================
-- Ochistka evristicheskih dannyh klassifikacii
-- ============================================================================

-- Udalyaem evristicheski naznachennye therapeutic_class (skript 04_classify)
UPDATE drugs SET therapeutic_class = NULL;

-- atc_code uzhe NULL dlya vseh, no na vsyakij sluchaj
UPDATE drugs SET atc_code = NULL;

-- ============================================================================
-- Podgotovka therapeutic_categories dlya realnyh ATH dannyh
-- ============================================================================

-- Udalyaem staroe view (budet peresozdano)
DROP VIEW IF EXISTS v_drugs_with_categories;

-- Udalyaem starye evristicheskie kategorii
DELETE FROM therapeutic_categories;

-- Peresozdaem view s novymi polyami
CREATE VIEW IF NOT EXISTS v_drugs_with_categories AS
SELECT
    d.id,
    d.name,
    d.therapeutic_class,
    d.atc_code,
    d.clinic_pharm_group,
    d.pharm_ther_group,
    tc.name as category_name,
    tc.parent_code,
    tc.level,
    tc.description as category_description
FROM drugs d
LEFT JOIN therapeutic_categories tc ON d.therapeutic_class = tc.code
ORDER BY d.name;

-- ============================================================================
-- Rollback script (zakommentirovano)
-- ============================================================================

/*
-- Dlya otkata migracii vypolnite:

DROP VIEW IF EXISTS v_drugs_with_categories;
DROP INDEX IF EXISTS idx_drugs_pharm_ther_group;
DROP INDEX IF EXISTS idx_drugs_clinic_pharm_group;

-- Vosstanovit view bez novyh polej
CREATE VIEW IF NOT EXISTS v_drugs_with_categories AS
SELECT
    d.id,
    d.name,
    d.therapeutic_class,
    d.atc_code,
    tc.name as category_name,
    tc.parent_code,
    tc.level,
    tc.description as category_description
FROM drugs d
LEFT JOIN therapeutic_categories tc ON d.therapeutic_class = tc.code
ORDER BY d.name;

-- SQLite ne podderzhivaet DROP COLUMN, nuzhno peresozdanie tablicy:
-- ALTER TABLE drugs DROP COLUMN clinic_pharm_group;
-- ALTER TABLE drugs DROP COLUMN pharm_ther_group;

-- Dlya vosstanovleniya evristicheskih kategorij:
-- python database/scripts/04_classify_therapeutic_categories.py
*/

-- ============================================================================
-- Validation queries
-- ============================================================================

/*
-- Posle primeneniya migracii vypolnite dlya proverki:

-- 1. Proverka novyh polej
PRAGMA table_info(drugs);
-- Dolzhny byt: clinic_pharm_group, pharm_ther_group

-- 2. Proverka chto therapeutic_class ochischen
SELECT COUNT(*) FROM drugs WHERE therapeutic_class IS NOT NULL;
-- Ozhidaetsya: 0

-- 3. Proverka chto therapeutic_categories pusta
SELECT COUNT(*) FROM therapeutic_categories;
-- Ozhidaetsya: 0

-- 4. Proverka view
SELECT * FROM v_drugs_with_categories LIMIT 5;
*/
