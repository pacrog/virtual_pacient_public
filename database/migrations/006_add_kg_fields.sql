-- Migration: 006_add_kg_fields.sql
-- Date: 2026-03-23
-- Description: Add knowledge graph fields to drugs table and create drug_nosologies table.
--              Also resets partial data from the 10-drug test run of vidal_parser.

-- ============================================================================
-- Sbroska testovyh dannyh (pervye 10 preparatov ot predydushchego zapuska)
-- ============================================================================

UPDATE drugs SET
    atc_code = NULL,
    therapeutic_class = NULL,
    clinic_pharm_group = NULL,
    pharm_ther_group = NULL;

-- ============================================================================
-- Novye tekstovye polya v tablice drugs
-- ============================================================================

ALTER TABLE drugs ADD COLUMN indications TEXT;
ALTER TABLE drugs ADD COLUMN contraindications TEXT;
ALTER TABLE drugs ADD COLUMN dosage_regimen TEXT;
ALTER TABLE drugs ADD COLUMN side_effects TEXT;
ALTER TABLE drugs ADD COLUMN pregnancy_use TEXT;
ALTER TABLE drugs ADD COLUMN liver_use TEXT;
ALTER TABLE drugs ADD COLUMN kidney_use TEXT;
ALTER TABLE drugs ADD COLUMN children_use TEXT;
ALTER TABLE drugs ADD COLUMN elderly_use TEXT;
ALTER TABLE drugs ADD COLUMN special_instructions TEXT;
ALTER TABLE drugs ADD COLUMN drug_interactions TEXT;
ALTER TABLE drugs ADD COLUMN pharmacokinetics TEXT;
ALTER TABLE drugs ADD COLUMN overdose TEXT;
ALTER TABLE drugs ADD COLUMN dispensing_conditions TEXT;
ALTER TABLE drugs ADD COLUMN molecule TEXT;
ALTER TABLE drugs ADD COLUMN manufacturer TEXT;

-- ============================================================================
-- Tablica svyazi Drug -> ICD-10 (nozologii)
-- ============================================================================

CREATE TABLE IF NOT EXISTS drug_nosologies (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    drug_id     INTEGER NOT NULL REFERENCES drugs(id) ON DELETE CASCADE,
    icd_code    TEXT    NOT NULL,
    icd_name    TEXT,
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_drug_nosologies_drug_id
    ON drug_nosologies(drug_id);

CREATE INDEX IF NOT EXISTS idx_drug_nosologies_icd_code
    ON drug_nosologies(icd_code);

-- ============================================================================
-- Indeksy na novye polya drugs
-- ============================================================================

CREATE INDEX IF NOT EXISTS idx_drugs_molecule
    ON drugs(molecule);

CREATE INDEX IF NOT EXISTS idx_drugs_manufacturer
    ON drugs(manufacturer);

-- ============================================================================
-- Obnovlenie view v_drugs_with_categories
-- ============================================================================

DROP VIEW IF EXISTS v_drugs_with_categories;

CREATE VIEW v_drugs_with_categories AS
SELECT
    d.id,
    d.name,
    d.molecule,
    d.manufacturer,
    d.therapeutic_class,
    d.atc_code,
    d.clinic_pharm_group,
    d.pharm_ther_group,
    d.indications,
    d.contraindications,
    d.dosage_regimen,
    d.side_effects,
    d.pregnancy_use,
    d.liver_use,
    d.kidney_use,
    d.children_use,
    d.elderly_use,
    d.special_instructions,
    d.drug_interactions,
    d.pharmacokinetics,
    d.overdose,
    d.dispensing_conditions,
    d.prescription_status,
    d.is_canonical,
    tc.name          AS category_name,
    tc.parent_code,
    tc.level,
    tc.description   AS category_description
FROM drugs d
LEFT JOIN therapeutic_categories tc ON d.therapeutic_class = tc.code
ORDER BY d.name;
