from __future__ import annotations

from typing import Dict, Iterable, List, Optional

try:  # pragma: no cover - optional dependency
    import asyncpg
except ImportError:  # pragma: no cover
    asyncpg = None  # type: ignore

from pydantic import BaseModel


class DrugRecord(BaseModel):
    slug: str
    name: str
    category: str
    indications: List[str]
    flags: Dict[str, str]
    expiry_days_left: int
    sales_plan_units: int
    complementary_slugs: List[str]
    dosage_forms: List[str]


class DataRepository:
    def __init__(self, dsn: Optional[str] = None) -> None:
        self._dsn = dsn or ""
        self._cache: Optional[List[DrugRecord]] = None
        self._db_available = asyncpg is not None and bool(self._dsn)

    async def fetch_drugs_by_category(self, category: str) -> List[DrugRecord]:
        if self._db_available:
            try:
                conn = await asyncpg.connect(self._dsn)
                try:
                    rows = await conn.fetch(
                        """
                        SELECT data
                        FROM drugs
                        WHERE (data->>'category') = $1
                        """,
                        category,
                    )
                finally:
                    await conn.close()
                return [DrugRecord.parse_raw(row["data"]) for row in rows]
            except Exception:
                self._db_available = False
        return [record for record in self._load_local() if record.category == category]

    async def fetch_drugs_by_slugs(self, slugs: Iterable[str]) -> List[DrugRecord]:
        slugs_list = list(slugs)
        if not slugs_list:
            return []
        if self._db_available:
            try:
                conn = await asyncpg.connect(self._dsn)
                try:
                    rows = await conn.fetch(
                        """
                        SELECT data
                        FROM drugs
                        WHERE (data->>'slug') = ANY($1::text[])
                        """,
                        slugs_list,
                    )
                finally:
                    await conn.close()
                return [DrugRecord.parse_raw(row["data"]) for row in rows]
            except Exception:
                self._db_available = False
        cache = self._load_local()
        return [record for record in cache if record.slug in slugs_list]

    def _load_local(self) -> List[DrugRecord]:
        if self._cache is None:
            from pathlib import Path
            import json

            base_path = Path(__file__).resolve()
            candidates = [
                base_path.parents[3] / "data" / "vidal_orvi_dataset.json",
                base_path.parents[4] / "virtual_patient_bot" / "data" / "vidal_orvi_dataset.json",
            ]
            dataset_path = next((path for path in candidates if path.exists()), None)
            if dataset_path is None:
                raise FileNotFoundError("vidal_orvi_dataset.json not found")
            payload = json.loads(dataset_path.read_text(encoding="utf-8"))
            self._cache = [DrugRecord(**record) for record in payload.get("drugs", [])]
        return self._cache


repository = DataRepository()
