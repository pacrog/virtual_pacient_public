-- Migration: 009_rebuild_fts.sql
-- Date: 2026-03-24
-- Description: Rebuild drugs_fts to index indications + molecule instead of description.
--   Old FTS indexed (name, title, description) — description is SEO metadata with no clinical terms.
--   New FTS indexes (name, title, indications, molecule) — covers clinical queries like "ОРВИ", "жаропонижающее".

DROP TRIGGER IF EXISTS drugs_fts_insert;
DROP TRIGGER IF EXISTS drugs_fts_delete;
DROP TRIGGER IF EXISTS drugs_fts_update;
DROP TABLE IF EXISTS drugs_fts;

CREATE VIRTUAL TABLE drugs_fts USING fts5(
    name,
    title,
    indications,
    molecule,
    content=drugs,
    content_rowid=id
);

INSERT INTO drugs_fts(rowid, name, title, indications, molecule)
    SELECT id, name, title, indications, molecule FROM drugs;

CREATE TRIGGER drugs_fts_insert AFTER INSERT ON drugs BEGIN
    INSERT INTO drugs_fts(rowid, name, title, indications, molecule)
    VALUES (new.id, new.name, new.title, new.indications, new.molecule);
END;

CREATE TRIGGER drugs_fts_delete AFTER DELETE ON drugs BEGIN
    INSERT INTO drugs_fts(drugs_fts, rowid, name, title, indications, molecule)
    VALUES ('delete', old.id, old.name, old.title, old.indications, old.molecule);
END;

CREATE TRIGGER drugs_fts_update AFTER UPDATE ON drugs BEGIN
    INSERT INTO drugs_fts(drugs_fts, rowid, name, title, indications, molecule)
    VALUES ('delete', old.id, old.name, old.title, old.indications, old.molecule);
    INSERT INTO drugs_fts(rowid, name, title, indications, molecule)
    VALUES (new.id, new.name, new.title, new.indications, new.molecule);
END;
