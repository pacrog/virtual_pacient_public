"""
DialogDB - SQLite storage for virtual patient dialog sessions.

Tables:
  dialogs    - one row per completed dialog session
  messages   - individual turns (student / patient)
  evaluations - LLM evaluation scores attached to a dialog
"""

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

_CREATE_DIALOGS = """
CREATE TABLE IF NOT EXISTS dialogs (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id           TEXT    UNIQUE NOT NULL,
    user_id              TEXT    NOT NULL,
    scenario_id          TEXT    NOT NULL,
    scenario_title       TEXT,
    scenario_generated_at TEXT,
    started_at           TEXT,
    ended_at             TEXT,
    total_turns          INTEGER DEFAULT 0,
    metadata             TEXT,
    created_at           TEXT    DEFAULT (datetime('now'))
)
"""

_CREATE_MESSAGES = """
CREATE TABLE IF NOT EXISTS messages (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    dialog_id            INTEGER NOT NULL REFERENCES dialogs(id),
    role                 TEXT    NOT NULL,
    text                 TEXT    NOT NULL,
    timestamp            TEXT,
    llm_response_ms      REAL,
    confidence           REAL,
    tokens_used          INTEGER,
    retrieved_drugs_count INTEGER,
    model                TEXT,
    fsm_phase            TEXT,
    intent               TEXT,
    metadata             TEXT
)
"""

_CREATE_EVALUATIONS = """
CREATE TABLE IF NOT EXISTS evaluations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    dialog_id       INTEGER UNIQUE NOT NULL REFERENCES dialogs(id),
    total_score     REAL,
    grade           TEXT,
    criteria        TEXT,
    recommendations TEXT,
    feedback_text   TEXT
)
"""

_CREATE_COMPETENCY_LABELS = """
CREATE TABLE IF NOT EXISTS competency_labels (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    dialog_id        INTEGER UNIQUE NOT NULL REFERENCES dialogs(id),
    competency_level TEXT    NOT NULL,
    block_a_score    REAL,
    block_b_score    REAL,
    annotator        TEXT,
    notes            TEXT,
    created_at       TEXT    DEFAULT (datetime('now'))
)
"""

_CREATE_FEEDBACK = """
CREATE TABLE IF NOT EXISTS user_feedback (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    dialog_id     INTEGER REFERENCES dialogs(id),
    user_id       TEXT,
    pharmacist_id TEXT,
    text          TEXT NOT NULL,
    created_at    TEXT DEFAULT (datetime('now'))
)
"""

_CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_dialogs_user ON dialogs(user_id)",
    "CREATE INDEX IF NOT EXISTS idx_dialogs_scenario ON dialogs(scenario_id)",
    "CREATE INDEX IF NOT EXISTS idx_messages_dialog ON messages(dialog_id)",
    "CREATE INDEX IF NOT EXISTS idx_feedback_dialog ON user_feedback(dialog_id)",
]

# Columns added after initial release — applied via ALTER TABLE if missing
_MIGRATIONS = [
    "ALTER TABLE dialogs ADD COLUMN scenario_generated_at TEXT",
    "ALTER TABLE dialogs ADD COLUMN pharmacist_id TEXT",
    "ALTER TABLE messages ADD COLUMN llm_response_ms REAL",
    "ALTER TABLE messages ADD COLUMN confidence REAL",
    "ALTER TABLE messages ADD COLUMN tokens_used INTEGER",
    "ALTER TABLE messages ADD COLUMN retrieved_drugs_count INTEGER",
    "ALTER TABLE messages ADD COLUMN model TEXT",
    "ALTER TABLE messages ADD COLUMN fsm_phase TEXT",
    "ALTER TABLE messages ADD COLUMN intent TEXT",
    "CREATE INDEX IF NOT EXISTS idx_dialogs_pharmacist ON dialogs(pharmacist_id)",
    "CREATE INDEX IF NOT EXISTS idx_competency_labels_dialog ON competency_labels(dialog_id)",
]


def _turn_to_dict(turn) -> Dict:
    """Normalise DialogTurn dataclass or plain dict to dict."""
    if isinstance(turn, dict):
        return turn
    return {
        "role": turn.role,
        "text": turn.text,
        "timestamp": turn.timestamp or datetime.now().isoformat(),
        "metadata": {},
    }


class DialogDB:
    """
    SQLite-backed repository for dialog history.

    Thread-safety note: uses check_same_thread=False; caller must ensure
    that concurrent writes are serialised (single-process Telegram bot is fine).
    """

    def __init__(self, db_path: Optional[Path] = None):
        if db_path is None:
            db_path = Path(__file__).parent / "dialogs.db"

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            detect_types=sqlite3.PARSE_DECLTYPES,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")

        self._init_schema()
        logger.info("DialogDB initialised: %s", self.db_path)

    def _init_schema(self):
        cur = self._conn.cursor()
        cur.execute(_CREATE_DIALOGS)
        cur.execute(_CREATE_MESSAGES)
        cur.execute(_CREATE_EVALUATIONS)
        cur.execute(_CREATE_COMPETENCY_LABELS)
        cur.execute(_CREATE_FEEDBACK)
        for idx in _CREATE_INDEXES:
            cur.execute(idx)
        # Apply migrations idempotently (ignore if column already exists)
        for migration in _MIGRATIONS:
            try:
                cur.execute(migration)
            except sqlite3.OperationalError:
                pass
        self._conn.commit()

    def save_dialog(
        self,
        user_id: str,
        scenario_id: str,
        scenario_title: str,
        dialog_history: List,
        retrieved_drugs: Optional[List[str]] = None,
        evaluation: Optional[Dict] = None,
        metadata: Optional[Dict] = None,
        turn_metadata: Optional[List[Dict]] = None,
        scenario_generated_at: Optional[str] = None,
        pharmacist_id: Optional[str] = None,
    ) -> int:
        """
        Persist a completed dialog and return the new dialog id.

        dialog_history may contain DialogTurn dataclass objects or plain dicts.
        turn_metadata is a list aligned index-for-index with dialog_history;
        each element is a dict with optional keys:
          llm_response_ms, confidence, tokens_used, retrieved_drugs_count, model, fsm_phase
        Student turns typically have None for LLM metric fields.
        pharmacist_id is a stable human-readable identifier (name or code) for the
        pharmacist, distinct from the per-session user_id UUID.
        """
        turns = [_turn_to_dict(t) for t in dialog_history]
        turn_meta = turn_metadata or []

        started_at = turns[0]["timestamp"] if turns else datetime.now().isoformat()
        ended_at = turns[-1]["timestamp"] if turns else datetime.now().isoformat()

        now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_id = f"{user_id}_{scenario_id}_{now_str}"

        meta_blob = json.dumps(
            {**(metadata or {}), "retrieved_drugs": retrieved_drugs or []},
            ensure_ascii=False,
        )

        cur = self._conn.cursor()
        try:
            cur.execute(
                """
                INSERT INTO dialogs
                    (session_id, user_id, scenario_id, scenario_title,
                     scenario_generated_at, started_at, ended_at, total_turns,
                     metadata, pharmacist_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    str(user_id),
                    scenario_id,
                    scenario_title,
                    scenario_generated_at,
                    started_at,
                    ended_at,
                    len(turns),
                    meta_blob,
                    pharmacist_id,
                ),
            )
            dialog_id = cur.lastrowid

            rows = []
            for i, t in enumerate(turns):
                tm = turn_meta[i] if i < len(turn_meta) else {}
                rows.append((
                    dialog_id,
                    t["role"],
                    t["text"],
                    t.get("timestamp"),
                    tm.get("llm_response_ms"),
                    tm.get("confidence"),
                    tm.get("tokens_used"),
                    tm.get("retrieved_drugs_count"),
                    tm.get("model"),
                    tm.get("fsm_phase"),
                    tm.get("intent"),
                    json.dumps(t.get("metadata") or {}, ensure_ascii=False),
                ))

            cur.executemany(
                """
                INSERT INTO messages
                    (dialog_id, role, text, timestamp,
                     llm_response_ms, confidence, tokens_used,
                     retrieved_drugs_count, model, fsm_phase, intent, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

            if evaluation:
                cur.execute(
                    """
                    INSERT INTO evaluations
                        (dialog_id, total_score, grade, criteria, recommendations, feedback_text)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        dialog_id,
                        evaluation.get("total_score"),
                        evaluation.get("grade"),
                        json.dumps(evaluation.get("criteria") or {}, ensure_ascii=False),
                        json.dumps(
                            evaluation.get("recommendations") or [], ensure_ascii=False
                        ),
                        evaluation.get("feedback_text"),
                    ),
                )

            self._conn.commit()
            logger.info("Dialog saved: id=%d session=%s turns=%d", dialog_id, session_id, len(turns))
            return dialog_id

        except Exception:
            self._conn.rollback()
            logger.exception("Failed to save dialog for user=%s scenario=%s", user_id, scenario_id)
            raise

    def get_recent_dialogs(self, limit: int = 10) -> List[Dict]:
        """Return the most recent N dialogs (without messages)."""
        cur = self._conn.execute(
            "SELECT * FROM dialogs ORDER BY created_at DESC LIMIT ?", (limit,)
        )
        return [dict(row) for row in cur.fetchall()]

    def get_user_dialogs(self, user_id: str) -> List[Dict]:
        """Return all dialogs for a given user (newest first)."""
        cur = self._conn.execute(
            "SELECT * FROM dialogs WHERE user_id=? ORDER BY created_at DESC",
            (str(user_id),),
        )
        return [dict(row) for row in cur.fetchall()]

    def get_scenario_dialogs(self, scenario_id: str) -> List[Dict]:
        """Return all dialogs for a given scenario (newest first)."""
        cur = self._conn.execute(
            "SELECT * FROM dialogs WHERE scenario_id=? ORDER BY created_at DESC",
            (scenario_id,),
        )
        return [dict(row) for row in cur.fetchall()]

    def analyze_dialogs(self) -> Dict:
        """Aggregate stats across all dialogs."""
        cur = self._conn.execute(
            "SELECT COUNT(*) as total, AVG(total_turns) as avg_turns FROM dialogs"
        )
        row = dict(cur.fetchone())

        scenario_cur = self._conn.execute(
            "SELECT scenario_id, COUNT(*) as cnt FROM dialogs GROUP BY scenario_id ORDER BY cnt DESC"
        )
        scenarios = {r["scenario_id"]: r["cnt"] for r in scenario_cur.fetchall()}

        llm_cur = self._conn.execute(
            """SELECT AVG(llm_response_ms) as avg_ms, MAX(llm_response_ms) as max_ms
               FROM messages WHERE role='patient' AND llm_response_ms IS NOT NULL"""
        )
        llm_row = dict(llm_cur.fetchone())

        return {
            "total_dialogs": row["total"] or 0,
            "avg_turns_per_dialog": round(row["avg_turns"] or 0, 2),
            "scenarios": scenarios,
            "avg_llm_response_ms": round(llm_row["avg_ms"] or 0, 1),
            "max_llm_response_ms": round(llm_row["max_ms"] or 0, 1),
        }

    def get_dialog_messages(self, dialog_id: int) -> List[Dict]:
        """Return all messages for a dialog in order."""
        cur = self._conn.execute(
            """SELECT role, text, timestamp, llm_response_ms, confidence,
                      tokens_used, retrieved_drugs_count, model, fsm_phase, intent
               FROM messages WHERE dialog_id=? ORDER BY id""",
            (dialog_id,),
        )
        return [dict(row) for row in cur.fetchall()]

    def get_unlabeled_dialogs(self, limit: int = 50) -> List[Dict]:
        """Return dialogs that have no competency label yet, newest first."""
        cur = self._conn.execute(
            """
            SELECT d.* FROM dialogs d
            LEFT JOIN competency_labels cl ON cl.dialog_id = d.id
            WHERE cl.id IS NULL
            ORDER BY d.created_at DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [dict(row) for row in cur.fetchall()]

    def get_labeled_dialogs(self) -> List[Dict]:
        """Return all dialogs that have a competency label, with label fields."""
        cur = self._conn.execute(
            """
            SELECT d.*, cl.competency_level, cl.block_a_score, cl.block_b_score,
                   cl.annotator, cl.notes, cl.created_at AS labeled_at
            FROM dialogs d
            JOIN competency_labels cl ON cl.dialog_id = d.id
            ORDER BY cl.created_at DESC
            """
        )
        return [dict(row) for row in cur.fetchall()]

    def save_competency_label(
        self,
        dialog_id: int,
        competency_level: str,
        block_a_score: Optional[float] = None,
        block_b_score: Optional[float] = None,
        annotator: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> int:
        """
        Upsert a competency label for a dialog.

        competency_level: 'low' | 'medium' | 'high'
        block_a_score: 0-100, medical correctness (60% weight in H3)
        block_b_score: 0-100, sales/communication skills (40% weight in H3)
        """
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO competency_labels
                (dialog_id, competency_level, block_a_score, block_b_score,
                 annotator, notes)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(dialog_id) DO UPDATE SET
                competency_level = excluded.competency_level,
                block_a_score    = excluded.block_a_score,
                block_b_score    = excluded.block_b_score,
                annotator        = excluded.annotator,
                notes            = excluded.notes,
                created_at       = datetime('now')
            """,
            (dialog_id, competency_level, block_a_score, block_b_score,
             annotator, notes),
        )
        self._conn.commit()
        label_id = cur.lastrowid
        logger.info(
            "Competency label saved: dialog_id=%d level=%s", dialog_id, competency_level
        )
        return label_id

    def get_pharmacist_dialogs(self, pharmacist_id: str) -> List[Dict]:
        """Return all dialogs for a given pharmacist (by pharmacist_id), newest first."""
        cur = self._conn.execute(
            "SELECT * FROM dialogs WHERE pharmacist_id=? ORDER BY created_at DESC",
            (pharmacist_id,),
        )
        return [dict(row) for row in cur.fetchall()]

    def get_played_scenario_ids(self, pharmacist_id: str) -> set:
        """Вернуть множество scenario_id, пройденных данным фармацевтом."""
        cur = self._conn.execute(
            "SELECT DISTINCT scenario_id FROM dialogs WHERE pharmacist_id=?",
            (pharmacist_id,),
        )
        return {row["scenario_id"] for row in cur.fetchall()}

    def save_feedback(
        self,
        text: str,
        dialog_id: Optional[int] = None,
        user_id: Optional[str] = None,
        pharmacist_id: Optional[str] = None,
    ) -> int:
        """Save free-text user feedback optionally linked to a dialog."""
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO user_feedback (dialog_id, user_id, pharmacist_id, text)
            VALUES (?, ?, ?, ?)
            """,
            (dialog_id, user_id, pharmacist_id, text),
        )
        self._conn.commit()
        feedback_id = cur.lastrowid
        logger.info("Feedback saved: id=%d dialog_id=%s", feedback_id, dialog_id)
        return feedback_id

    def close(self):
        self._conn.close()
