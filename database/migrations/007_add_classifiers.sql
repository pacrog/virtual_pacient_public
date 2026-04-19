-- Migration: 007_add_classifiers.sql
-- Date: 2026-03-23
-- Description: Add КФУ, КФГ, ФТГ classification tables and normalize group IDs on drugs.

-- ============================================================================
-- КФУ: Kliniko-farmakologicheskij ukazatel (ierarhiya s tochechnym kodom)
-- ============================================================================

CREATE TABLE IF NOT EXISTS clinic_pharm_indicators (
    code        TEXT PRIMARY KEY,   -- napr. '01.01.01.01'
    name        TEXT NOT NULL,
    parent_code TEXT,               -- napr. '01.01.01' dlya '01.01.01.01'
    level       INTEGER NOT NULL,   -- 2..5 (kolichestvo segmentov)
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_cpi_parent_code ON clinic_pharm_indicators(parent_code);
CREATE INDEX IF NOT EXISTS idx_cpi_level       ON clinic_pharm_indicators(level);

-- ============================================================================
-- KFG: Kliniko-farmakologicheskie gruppy (ploskij spravochnik)
-- ============================================================================

CREATE TABLE IF NOT EXISTS clinic_pharm_groups (
    id          INTEGER PRIMARY KEY,  -- ID iz URL /drugs/clinic-group/{id}
    name        TEXT NOT NULL,
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ============================================================================
-- FTG: Farmako-terapevticheskie gruppy (ploskij spravochnik)
-- ============================================================================

CREATE TABLE IF NOT EXISTS pharm_ther_groups (
    id          INTEGER PRIMARY KEY,  -- ID iz URL /drugs/pharm-group/{id}
    name        TEXT NOT NULL,
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ============================================================================
-- Normalizaciya ID grupp v tablice drugs
-- ============================================================================

ALTER TABLE drugs ADD COLUMN clinic_pharm_group_id INTEGER REFERENCES clinic_pharm_groups(id);
ALTER TABLE drugs ADD COLUMN pharm_ther_group_id   INTEGER REFERENCES pharm_ther_groups(id);

CREATE INDEX IF NOT EXISTS idx_drugs_clinic_pharm_group_id ON drugs(clinic_pharm_group_id);
CREATE INDEX IF NOT EXISTS idx_drugs_pharm_ther_group_id   ON drugs(pharm_ther_group_id);
