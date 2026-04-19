-- Migration: 008_add_flag_statuses.sql
-- Date: 2026-03-23
-- Description: Add ENUM-like status columns to drug_flags for efficient patient profile filtering.
--              Values: 'contraindicated' | 'caution' | 'allowed' | NULL (no data)

ALTER TABLE drug_flags ADD COLUMN pregnancy_status  TEXT;
ALTER TABLE drug_flags ADD COLUMN lactation_status  TEXT;
ALTER TABLE drug_flags ADD COLUMN liver_status      TEXT;
ALTER TABLE drug_flags ADD COLUMN kidney_status     TEXT;
ALTER TABLE drug_flags ADD COLUMN children_status   TEXT;
ALTER TABLE drug_flags ADD COLUMN elderly_status    TEXT;

CREATE INDEX IF NOT EXISTS idx_drug_flags_pregnancy_status ON drug_flags(pregnancy_status);
CREATE INDEX IF NOT EXISTS idx_drug_flags_lactation_status ON drug_flags(lactation_status);
CREATE INDEX IF NOT EXISTS idx_drug_flags_liver_status     ON drug_flags(liver_status);
CREATE INDEX IF NOT EXISTS idx_drug_flags_kidney_status    ON drug_flags(kidney_status);
CREATE INDEX IF NOT EXISTS idx_drug_flags_children_status  ON drug_flags(children_status);
CREATE INDEX IF NOT EXISTS idx_drug_flags_elderly_status   ON drug_flags(elderly_status);
