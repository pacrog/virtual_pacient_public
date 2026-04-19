"""
KG-сервис для детерминированного подбора препаратов по профилю пациента.

Использование:
    from kg.drug_graph import DrugGraph, PatientProfile

    graph = DrugGraph()
    drugs = graph.get_indicated_drugs("J06.9", PatientProfile(pregnant=True))
    by_atc = graph.group_by_atc(drugs)
"""

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
from contextlib import contextmanager


_DEFAULT_DB = Path(__file__).parent.parent / "database" / "vidal_drugs.db"


@dataclass
class PatientProfile:
    pregnant: bool = False
    lactating: bool = False
    liver_impairment: bool = False
    kidney_impairment: bool = False
    is_child: bool = False
    is_elderly: bool = False
    otc_only: bool = False


@dataclass
class DrugCandidate:
    id: int
    name: str
    atc_code: Optional[str]
    molecule: Optional[str]
    prescription_status: Optional[str]
    icd_name: Optional[str]
    pregnancy_status: Optional[str]
    lactation_status: Optional[str]
    liver_status: Optional[str]
    kidney_status: Optional[str]
    children_status: Optional[str]
    elderly_status: Optional[str]


class DrugGraph:
    def __init__(self, db_path: Optional[Path] = None):
        self._db_path = str(db_path or _DEFAULT_DB)
        if not Path(self._db_path).exists():
            raise FileNotFoundError(f"DB not found: {self._db_path}")

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    # =========================================================================
    # Основной метод: подбор препаратов
    # =========================================================================

    def get_indicated_drugs(
        self,
        icd_code: str,
        patient: Optional[PatientProfile] = None,
        limit: int = 100,
    ) -> List[DrugCandidate]:
        """Препараты, показанные при icd_code, отфильтрованные по профилю пациента.

        Если patient=None — возвращаются все препараты без фильтрации.
        """
        p = patient or PatientProfile()

        conditions = ["dn.icd_code = :icd_code"]
        params: Dict = {"icd_code": icd_code, "limit": limit}

        if p.pregnant:
            conditions.append(
                "(f.pregnancy_status IS NULL OR f.pregnancy_status != 'contraindicated')"
            )
        if p.lactating:
            conditions.append(
                "(f.lactation_status IS NULL OR f.lactation_status != 'contraindicated')"
            )
        if p.liver_impairment:
            conditions.append(
                "(f.liver_status IS NULL OR f.liver_status != 'contraindicated')"
            )
        if p.kidney_impairment:
            conditions.append(
                "(f.kidney_status IS NULL OR f.kidney_status != 'contraindicated')"
            )
        if p.is_child:
            conditions.append(
                "(f.children_status IS NULL OR f.children_status != 'contraindicated')"
            )
        if p.is_elderly:
            conditions.append(
                "(f.elderly_status IS NULL OR f.elderly_status != 'contraindicated')"
            )
        if p.otc_only:
            # 'Без рецепта' = OTC; 'Препарат отпускается по рецепту' = Rx
            conditions.append(
                "(d.prescription_status IS NULL OR d.prescription_status NOT LIKE '%по рецепту%')"
            )

        where = " AND ".join(conditions)
        sql = f"""
            SELECT DISTINCT
                d.id, d.name, d.atc_code, d.molecule, d.prescription_status,
                dn.icd_name,
                f.pregnancy_status, f.lactation_status,
                f.liver_status, f.kidney_status,
                f.children_status, f.elderly_status
            FROM drugs d
            JOIN drug_nosologies dn ON dn.drug_id = d.id
            LEFT JOIN drug_flags f ON f.drug_id = d.id
            WHERE {where}
            ORDER BY CASE WHEN d.molecule IS NULL THEN 1 ELSE 0 END, d.molecule, d.name
            LIMIT :limit
        """
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [DrugCandidate(**dict(r)) for r in rows]

    # =========================================================================
    # Группировка
    # =========================================================================

    def group_by_atc(
        self, drugs: List[DrugCandidate], level: int = 3
    ) -> Dict[str, List[DrugCandidate]]:
        """Сгруппировать список препаратов по ATX-префиксу заданного уровня.

        level=3 → код из 4 символов (напр. J05A), level=2 → 3 символа (J05).
        Уровень определяется по длине кода: L1=1, L2=3, L3=4, L4=5, L5=7.
        """
        prefix_len = {1: 1, 2: 3, 3: 4, 4: 5, 5: 7}.get(level, 4)
        groups: Dict[str, List[DrugCandidate]] = {}
        for d in drugs:
            key = (d.atc_code or "")[:prefix_len] or "—"
            groups.setdefault(key, []).append(d)
        return groups

    def group_by_molecule(
        self, drugs: List[DrugCandidate]
    ) -> Dict[str, List[DrugCandidate]]:
        """Сгруппировать по МНН. Препараты без МНН — под ключом ''."""
        groups: Dict[str, List[DrugCandidate]] = {}
        for d in drugs:
            key = d.molecule or ""
            groups.setdefault(key, []).append(d)
        return groups

    # =========================================================================
    # Альтернативы по МНН
    # =========================================================================

    def get_molecule_alternatives(
        self, drug_id: int, patient: Optional[PatientProfile] = None
    ) -> List[DrugCandidate]:
        """Все торговые названия с тем же МНН, что и у drug_id.

        Полезно для замены препарата (дженерики, аналоги).
        Возвращает пустой список, если у препарата нет МНН.
        """
        with self._conn() as conn:
            row = conn.execute(
                "SELECT molecule FROM drugs WHERE id = ?", (drug_id,)
            ).fetchone()
        if not row or not row["molecule"]:
            return []

        molecule = row["molecule"]
        p = patient or PatientProfile()
        conditions = ["d.molecule = :molecule", "d.id != :drug_id"]
        params: Dict = {"molecule": molecule, "drug_id": drug_id, "limit": 50}

        if p.pregnant:
            conditions.append(
                "(f.pregnancy_status IS NULL OR f.pregnancy_status != 'contraindicated')"
            )
        if p.is_child:
            conditions.append(
                "(f.children_status IS NULL OR f.children_status != 'contraindicated')"
            )
        if p.otc_only:
            # 'Без рецепта' = OTC; 'Препарат отпускается по рецепту' = Rx
            conditions.append(
                "(d.prescription_status IS NULL OR d.prescription_status NOT LIKE '%по рецепту%')"
            )

        where = " AND ".join(conditions)
        sql = f"""
            SELECT DISTINCT
                d.id, d.name, d.atc_code, d.molecule, d.prescription_status,
                NULL AS icd_name,
                f.pregnancy_status, f.lactation_status,
                f.liver_status, f.kidney_status,
                f.children_status, f.elderly_status
            FROM drugs d
            LEFT JOIN drug_flags f ON f.drug_id = d.id
            WHERE {where}
            ORDER BY d.name
            LIMIT :limit
        """
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [DrugCandidate(**dict(r)) for r in rows]

    def get_trade_names_by_molecule(self, molecule: str) -> List[str]:
        """Все торговые названия препаратов с данным МНН."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT name FROM drugs WHERE molecule = ? ORDER BY name",
                (molecule,),
            ).fetchall()
        return [r["name"] for r in rows]

    # =========================================================================
    # Вспомогательные запросы
    # =========================================================================

    def get_atc_path(self, atc_code: str) -> List[Dict]:
        """Цепочка узлов ATX от корня до данного кода.

        get_atc_path('N02BE01') → [N, N02, N02B, N02BE, N02BE01]
        """
        if not atc_code:
            return []
        prefixes = []
        for length in (1, 3, 4, 5, 7):
            if length <= len(atc_code):
                prefixes.append(atc_code[:length])
        if atc_code not in prefixes:
            prefixes.append(atc_code)

        placeholders = ",".join("?" * len(prefixes))
        sql = f"""
            SELECT code, name, parent_code, level
            FROM therapeutic_categories
            WHERE code IN ({placeholders})
            ORDER BY level, code
        """
        with self._conn() as conn:
            rows = conn.execute(sql, prefixes).fetchall()
        return [dict(r) for r in rows]

    def get_drug_context(self, drug_name: str) -> Dict:
        """KG-контекст препарата для judge: флаги, противопоказания, дозировки, аналоги.

        Поиск сначала по точному совпадению имени, затем по LIKE.
        Возвращает пустые списки если препарат не найден.
        """
        with self._conn() as conn:
            row = conn.execute(
                "SELECT id, name, molecule FROM drugs WHERE LOWER(name) = LOWER(?) LIMIT 1",
                (drug_name,),
            ).fetchone()
            if not row:
                row = conn.execute(
                    "SELECT id, name, molecule FROM drugs WHERE LOWER(name) LIKE LOWER(?) LIMIT 1",
                    (f"%{drug_name}%",),
                ).fetchone()
            if not row:
                return {
                    "name": drug_name,
                    "molecule": None,
                    "contraindications": [],
                    "dosages": [],
                    "drug_flags": {},
                    "alternatives": [],
                }

            drug_id = int(row["id"])
            molecule = row["molecule"]

            flags_row = conn.execute(
                "SELECT pregnancy_status, lactation_status, liver_status, "
                "kidney_status, children_status, elderly_status "
                "FROM drug_flags WHERE drug_id = ?",
                (drug_id,),
            ).fetchone()

            contra_rows = conn.execute(
                "SELECT c.text FROM drug_contraindications dc "
                "JOIN contraindications c ON c.id = dc.contraindication_id "
                "WHERE dc.drug_id = ? LIMIT 15",
                (drug_id,),
            ).fetchall()

            dosage_rows = conn.execute(
                "SELECT population, route, single_dose, frequency, "
                "max_daily_dose, duration "
                "FROM dosages WHERE drug_id = ? LIMIT 10",
                (drug_id,),
            ).fetchall()

        alternatives = self.get_trade_names_by_molecule(molecule) if molecule else []

        return {
            "name": row["name"],
            "molecule": molecule,
            "contraindications": [r["text"] for r in contra_rows],
            "dosages": [dict(r) for r in dosage_rows],
            "drug_flags": dict(flags_row) if flags_row else {},
            "alternatives": [
                a for a in alternatives if a.lower() != row["name"].lower()
            ][:10],
        }

    def summary(self, drugs: List[DrugCandidate]) -> Dict:
        """Краткая статистика по списку препаратов."""
        total = len(drugs)
        otc = sum(
            1 for d in drugs
            if d.prescription_status and "по рецепту" not in d.prescription_status.lower()
        )
        molecules = len({d.molecule for d in drugs if d.molecule})
        atc_classes = len({(d.atc_code or "")[:4] for d in drugs if d.atc_code})
        contra_counts = {
            "pregnancy": sum(1 for d in drugs if d.pregnancy_status == "contraindicated"),
            "children":  sum(1 for d in drugs if d.children_status  == "contraindicated"),
            "liver":     sum(1 for d in drugs if d.liver_status      == "contraindicated"),
            "kidney":    sum(1 for d in drugs if d.kidney_status     == "contraindicated"),
        }
        return {
            "total": total,
            "otc": otc,
            "unique_molecules": molecules,
            "atc_classes_l3": atc_classes,
            "contraindicated_counts": contra_counts,
        }
