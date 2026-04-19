"""
SQLite хранилище для pre-generated сценариев.

Таблица scenarios: id, topic, icd_name, title, difficulty, data (JSON), created_at
"""

import sqlite3
import json
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any

logger = logging.getLogger(__name__)

_DEFAULT_DB_PATH = Path(__file__).parent / "scenarios.db"

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS scenarios (
    id         TEXT PRIMARY KEY,
    topic      TEXT NOT NULL,
    icd_name   TEXT,
    title      TEXT NOT NULL,
    difficulty TEXT NOT NULL,
    data       TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

_CREATE_INDEX_TOPIC = "CREATE INDEX IF NOT EXISTS idx_topic ON scenarios(topic);"
_CREATE_INDEX_TOPIC_DIFF = (
    "CREATE INDEX IF NOT EXISTS idx_topic_diff ON scenarios(topic, difficulty);"
)


class ScenariosDB:
    """Thin SQLite wrapper для сценариев."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self._db_path = str(db_path or _DEFAULT_DB_PATH)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(_CREATE_TABLE_SQL)
            conn.execute(_CREATE_INDEX_TOPIC)
            conn.execute(_CREATE_INDEX_TOPIC_DIFF)
            # Migration: add icd_name column to existing DBs
            cols = {r[1] for r in conn.execute("PRAGMA table_info(scenarios)").fetchall()}
            if "icd_name" not in cols:
                conn.execute("ALTER TABLE scenarios ADD COLUMN icd_name TEXT")
                logger.info("Migrated scenarios table: added icd_name column")
            conn.commit()
        logger.info("ScenariosDB initialised at %s", self._db_path)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def insert(self, scenario_id: str, topic: str, title: str,
               difficulty: str, data: Dict[str, Any], created_at: str,
               icd_name: Optional[str] = None) -> None:
        sql = """
            INSERT OR REPLACE INTO scenarios (id, topic, icd_name, title, difficulty, data, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """
        with self._connect() as conn:
            conn.execute(sql, (
                scenario_id, topic, icd_name, title, difficulty,
                json.dumps(data, ensure_ascii=False), created_at
            ))
            conn.commit()

    def delete(self, scenario_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM scenarios WHERE id = ?", (scenario_id,))
            conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_by_id(self, scenario_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT data FROM scenarios WHERE id = ?", (scenario_id,)
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["data"])

    def list_by_topic(self, topic: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, title, difficulty, created_at FROM scenarios WHERE topic = ? ORDER BY created_at DESC",
                (topic,)
            ).fetchall()
        return [dict(r) for r in rows]

    def list_topics(self) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT topic FROM scenarios ORDER BY topic"
            ).fetchall()
        return [r["topic"] for r in rows]

    def list_topics_with_meta(self) -> List[Dict[str, Any]]:
        """Return one row per unique topic with icd_name and scenario count."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT topic,
                       MAX(icd_name) AS icd_name,
                       COUNT(*)      AS count
                FROM scenarios
                GROUP BY topic
                ORDER BY topic
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM scenarios").fetchone()
        return row["cnt"]

    def get_random_by_topic_difficulty(self, topic: str, difficulty: str) -> Optional[Dict[str, Any]]:
        """Вернуть случайный сценарий по теме и сложности."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT data FROM scenarios WHERE topic = ? AND difficulty = ? ORDER BY RANDOM() LIMIT 1",
                (topic, difficulty)
            ).fetchone()
        return json.loads(row["data"]) if row else None

    def count_by_topic_difficulty(self, topic: str, difficulty: str) -> int:
        """Количество сценариев по теме и сложности."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM scenarios WHERE topic = ? AND difficulty = ?",
                (topic, difficulty)
            ).fetchone()
        return row["cnt"]

    def get_random_by_topic(self, topic: str) -> Optional[Dict[str, Any]]:
        """Вернуть случайный сценарий по теме (любой сложности)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT data FROM scenarios WHERE topic = ? ORDER BY RANDOM() LIMIT 1",
                (topic,)
            ).fetchone()
        return json.loads(row["data"]) if row else None

    def count_by_topic(self, topic: str) -> int:
        """Количество сценариев по теме (любой сложности)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM scenarios WHERE topic = ?",
                (topic,)
            ).fetchone()
        return row["cnt"]

    def get_ids_by_topic(self, topic: str) -> list:
        """Вернуть все id сценариев по теме."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id FROM scenarios WHERE topic = ?",
                (topic,)
            ).fetchall()
        return [r["id"] for r in rows]

    def get_random_from_topics(self, topics: list, exclude_ids: list = None) -> Optional[Dict[str, Any]]:
        """Вернуть случайный сценарий из любого топика в списке, исключая пройденные."""
        placeholders_topics = ",".join("?" * len(topics))
        params: list = list(topics)
        if exclude_ids:
            placeholders_excl = ",".join("?" * len(exclude_ids))
            query = (
                f"SELECT data FROM scenarios WHERE topic IN ({placeholders_topics})"
                f" AND id NOT IN ({placeholders_excl}) ORDER BY RANDOM() LIMIT 1"
            )
            params += list(exclude_ids)
        else:
            query = f"SELECT data FROM scenarios WHERE topic IN ({placeholders_topics}) ORDER BY RANDOM() LIMIT 1"
        with self._connect() as conn:
            row = conn.execute(query, params).fetchone()
        if row:
            return json.loads(row["data"])
        # Все пройдены — fallback без фильтра
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT data FROM scenarios WHERE topic IN ({placeholders_topics}) ORDER BY RANDOM() LIMIT 1",
                list(topics),
            ).fetchone()
        return json.loads(row["data"]) if row else None

    def get_ids_from_topics(self, topics: list) -> list:
        """Вернуть все id сценариев из списка топиков."""
        placeholders = ",".join("?" * len(topics))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT id FROM scenarios WHERE topic IN ({placeholders})", list(topics)
            ).fetchall()
        return [r["id"] for r in rows]

    def list_recent(self, n: int = 10) -> List[Dict[str, Any]]:
        """Вернуть N последних сценариев по дате создания (без data — только мета)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, topic, icd_name, title, difficulty, created_at
                FROM scenarios
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (n,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_random_excluding(self, topic: str, exclude_ids: list) -> Optional[Dict[str, Any]]:
        """Вернуть случайный сценарий по теме, исключая уже пройденные.
        Если все пройдены — вернуть любой случайный (сброс)."""
        if exclude_ids:
            placeholders = ",".join("?" * len(exclude_ids))
            query = f"SELECT data FROM scenarios WHERE topic = ? AND id NOT IN ({placeholders}) ORDER BY RANDOM() LIMIT 1"
            params = [topic] + list(exclude_ids)
        else:
            query = "SELECT data FROM scenarios WHERE topic = ? ORDER BY RANDOM() LIMIT 1"
            params = [topic]
        with self._connect() as conn:
            row = conn.execute(query, params).fetchone()
        if row:
            return json.loads(row["data"])
        # Все сценарии пройдены — fallback на любой
        return self.get_random_by_topic(topic)
