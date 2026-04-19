"""
KGValidator — deterministic drug validation against the knowledge graph.

Resolves a drug name (or molecule) to a DB record and checks:
  - ICD relevance (drug_nosologies)
  - Patient safety flags (drug_flags)
  - Contraindication texts (drug_contraindications)
  - Dosage raw text for feedback (dosages)

Lookup strategy (fallback C = credit by molecule):
  1. Exact name match
  2. LIKE name match
  3. Molecule exact match on canonical drugs
  4. FTS search on name and molecule fields
  5. Fuzzy match via rapidfuzz (handles transcription typos)
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from rapidfuzz import fuzz, process as rfprocess

from kg.drug_graph import PatientProfile

logger = logging.getLogger(__name__)

_FUZZY_SCORE_THRESHOLD = 70  # minimum rapidfuzz ratio to accept a match


_DEFAULT_DB = Path(__file__).parent.parent / "database" / "vidal_drugs.db"


@dataclass
class ResolvedDrug:
    drug_id: int
    name: str
    molecule: Optional[str]
    atc_code: Optional[str]
    matched_by: str  # 'exact' | 'like' | 'molecule' | 'fts' | 'fuzzy'


@dataclass
class KGValidationResult:
    drug_found: bool
    resolved: Optional[ResolvedDrug]
    drug_relevant: bool          # icd_code present in drug_nosologies
    flags_violated: List[str]    # patient risk factor names that are contraindicated
    contraindications: List[str] # contraindication_text values (top 5)
    dosage_raw: Optional[str]    # raw dosage text from DB for LLM feedback

    @property
    def drug_correct(self) -> bool:
        """Drug is known, relevant for the ICD, and has no safety violations."""
        return self.drug_found and self.drug_relevant and not self.flags_violated

    @property
    def has_safety_issue(self) -> bool:
        return bool(self.flags_violated)


class KGValidator:
    """Validates pharmacist student answers against vidal_drugs.db."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._db_path = str(db_path or _DEFAULT_DB)
        self._name_cache: Optional[Dict[str, int]] = None  # lower(name) -> id

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def resolve_drug(self, name: str) -> Optional[ResolvedDrug]:
        """Find drug record by trade name or molecule name.

        Returns None if nothing found in the DB.
        """
        if not name or not name.strip():
            return None

        name = name.strip()

        with self._conn() as conn:
            # 1. Exact name match (case-insensitive)
            row = conn.execute(
                "SELECT id, name, molecule, atc_code FROM drugs "
                "WHERE lower(name) = lower(?) LIMIT 1",
                (name,),
            ).fetchone()
            if row:
                return ResolvedDrug(
                    drug_id=row["id"], name=row["name"],
                    molecule=row["molecule"], atc_code=row["atc_code"],
                    matched_by="exact",
                )

            # 2. Substring LIKE match
            row = conn.execute(
                "SELECT id, name, molecule, atc_code FROM drugs "
                "WHERE lower(name) LIKE lower(?) LIMIT 1",
                (f"%{name}%",),
            ).fetchone()
            if row:
                return ResolvedDrug(
                    drug_id=row["id"], name=row["name"],
                    molecule=row["molecule"], atc_code=row["atc_code"],
                    matched_by="like",
                )

            # 3. Molecule exact match — fallback C (credit by MNN)
            row = conn.execute(
                "SELECT id, name, molecule, atc_code FROM drugs "
                "WHERE lower(molecule) = lower(?) AND is_canonical = 1 LIMIT 1",
                (name,),
            ).fetchone()
            if row:
                return ResolvedDrug(
                    drug_id=row["id"], name=row["name"],
                    molecule=row["molecule"], atc_code=row["atc_code"],
                    matched_by="molecule",
                )

            # 4. FTS search on name and molecule columns
            try:
                fts_rows = conn.execute(
                    "SELECT rowid FROM drugs_fts "
                    "WHERE drugs_fts MATCH ? LIMIT 1",
                    (f'"{name}"',),
                ).fetchall()
                if fts_rows:
                    drug_id = fts_rows[0]["rowid"]
                    row = conn.execute(
                        "SELECT id, name, molecule, atc_code FROM drugs "
                        "WHERE id = ? LIMIT 1",
                        (drug_id,),
                    ).fetchone()
                    if row:
                        return ResolvedDrug(
                            drug_id=row["id"], name=row["name"],
                            molecule=row["molecule"], atc_code=row["atc_code"],
                            matched_by="fts",
                        )
            except sqlite3.OperationalError:
                pass

            # 5. Fuzzy match — handles voice transcription typos
            fuzzy_match = self._fuzzy_resolve(name, conn)
            if fuzzy_match:
                return fuzzy_match

        return None

    def _load_name_cache(self, conn: sqlite3.Connection) -> Dict[str, int]:
        """Load all drug names into memory for fuzzy matching (~27K rows)."""
        if self._name_cache is None:
            rows = conn.execute("SELECT id, name FROM drugs").fetchall()
            self._name_cache = {row["name"].lower(): row["id"] for row in rows}
        return self._name_cache

    def _fuzzy_resolve(
        self, name: str, conn: sqlite3.Connection
    ) -> Optional[ResolvedDrug]:
        """Find best fuzzy match among all drug names using rapidfuzz.

        Uses fuzz.ratio (strict Levenshtein-based) to handle voice
        transcription typos like Пеносол->Пиносол, Стоптусин->Стоптуссин.
        """
        cache = self._load_name_cache(conn)
        query_lower = name.lower()

        result = rfprocess.extractOne(
            query_lower,
            cache.keys(),
            scorer=fuzz.ratio,
            score_cutoff=_FUZZY_SCORE_THRESHOLD,
        )
        if result is None:
            return None

        best_name_lower, best_score, _ = result
        drug_id = cache[best_name_lower]
        row = conn.execute(
            "SELECT id, name, molecule, atc_code FROM drugs WHERE id = ? LIMIT 1",
            (drug_id,),
        ).fetchone()
        if not row:
            return None

        logger.info(
            "Fuzzy match: '%s' -> '%s' (score=%.1f)", name, row["name"], best_score
        )
        return ResolvedDrug(
            drug_id=row["id"],
            name=row["name"],
            molecule=row["molecule"],
            atc_code=row["atc_code"],
            matched_by="fuzzy",
        )

    def validate(
        self,
        drug_name: str,
        icd_code: str,
        patient: PatientProfile,
    ) -> KGValidationResult:
        """Full KG validation for a drug recommended by the student.

        Args:
            drug_name: trade name or molecule name extracted from transcript
            icd_code: scenario ICD-10 code (e.g. 'K59.0')
            patient: patient risk profile for flag checking
        """
        resolved = self.resolve_drug(drug_name)
        if not resolved:
            return KGValidationResult(
                drug_found=False,
                resolved=None,
                drug_relevant=False,
                flags_violated=[],
                contraindications=[],
                dosage_raw=None,
            )

        drug_id = resolved.drug_id

        with self._conn() as conn:
            # ICD relevance — exact match first
            icd_row = conn.execute(
                "SELECT 1 FROM drug_nosologies "
                "WHERE drug_id = ? AND icd_code = ? LIMIT 1",
                (drug_id, icd_code),
            ).fetchone()
            drug_relevant = icd_row is not None

            # Hierarchical fallback: match on ICD block prefix (letter + first digit).
            # Handles umbrella codes: J06.9 (ОРВИ) -> prefix "J0" matches J00/J02/J03/J04
            # which are sub-codes of the same ICD block "J00-J06 Acute upper resp. infections".
            if not drug_relevant and len(icd_code) >= 2:
                prefix = icd_code[:2]
                prefix_row = conn.execute(
                    "SELECT 1 FROM drug_nosologies "
                    "WHERE drug_id = ? AND icd_code LIKE ? LIMIT 1",
                    (drug_id, f"{prefix}%"),
                ).fetchone()
                if prefix_row:
                    drug_relevant = True
                    logger.debug(
                        "ICD hierarchical match: scenario=%s drug_id=%d prefix=%s",
                        icd_code, drug_id, prefix,
                    )

            # Release-form fallback: LIKE lookup may have matched a different release form
            # (e.g. spray instead of tablets). If the matched drug is not ICD-relevant,
            # check whether any other drug with the same molecule IS relevant for this ICD.
            if not drug_relevant and resolved.molecule:
                prefix = icd_code[:2] if len(icd_code) >= 2 else icd_code
                mol_row = conn.execute(
                    "SELECT 1 FROM drug_nosologies dn "
                    "JOIN drugs d ON d.id = dn.drug_id "
                    "WHERE lower(d.molecule) = lower(?) "
                    "AND (dn.icd_code = ? OR dn.icd_code LIKE ?) LIMIT 1",
                    (resolved.molecule, icd_code, f"{prefix}%"),
                ).fetchone()
                if mol_row:
                    drug_relevant = True
                    logger.debug(
                        "ICD release-form fallback: drug=%s molecule=%s icd=%s — "
                        "another form of the same molecule is relevant",
                        resolved.name, resolved.molecule, icd_code,
                    )

            # Patient safety flags
            flags_violated: List[str] = []
            flag_row = conn.execute(
                "SELECT pregnancy_status, lactation_status, liver_status, "
                "kidney_status, children_status, elderly_status "
                "FROM drug_flags WHERE drug_id = ? LIMIT 1",
                (drug_id,),
            ).fetchone()
            if flag_row:
                checks = [
                    (patient.pregnant,          "pregnancy_status",  "беременность"),
                    (patient.lactating,          "lactation_status",  "лактация"),
                    (patient.liver_impairment,   "liver_status",      "нарушение функции печени"),
                    (patient.kidney_impairment,  "kidney_status",     "нарушение функции почек"),
                    (patient.is_child,           "children_status",   "детский возраст"),
                    (patient.is_elderly,         "elderly_status",    "пожилой возраст"),
                ]
                for condition, col, label in checks:
                    if condition and flag_row[col] == "contraindicated":
                        flags_violated.append(label)

            # Contraindication texts (top 5 for feedback)
            contra_rows = conn.execute(
                "SELECT c.contraindication_text "
                "FROM drug_contraindications dc "
                "JOIN contraindications c ON c.id = dc.contraindication_id "
                "WHERE dc.drug_id = ? LIMIT 5",
                (drug_id,),
            ).fetchall()
            contraindications = [r["contraindication_text"] for r in contra_rows]

            # Dosage raw text for adults (for LLM feedback)
            dosage_row = conn.execute(
                "SELECT raw_text FROM dosages "
                "WHERE drug_id = ? AND population = 'adults' LIMIT 1",
                (drug_id,),
            ).fetchone()
            dosage_raw = dosage_row["raw_text"] if dosage_row else None

        return KGValidationResult(
            drug_found=True,
            resolved=resolved,
            drug_relevant=drug_relevant,
            flags_violated=flags_violated,
            contraindications=contraindications,
            dosage_raw=dosage_raw,
        )


kg_validator = KGValidator()
