"""
CRUD-обёртка над ScenariosDB для работы с объектами Scenario.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from database.scenarios_db import ScenariosDB
from models.scenario import Scenario

logger = logging.getLogger(__name__)


class ScenarioSummary:
    """Краткое описание сценария для списков."""

    def __init__(self, id: str, title: str, difficulty: str, created_at: str) -> None:
        self.id = id
        self.title = title
        self.difficulty = difficulty
        self.created_at = created_at

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "difficulty": self.difficulty,
            "created_at": self.created_at,
        }


class ScenarioStorage:
    """
    Сохранение и загрузка сценариев через SQLite.

    Использует ScenariosDB как transport и Scenario Pydantic-модель
    для сериализации/десериализации.
    """

    def __init__(self, db: Optional[ScenariosDB] = None) -> None:
        self._db = db or ScenariosDB()

    def save(self, scenario: Scenario) -> None:
        topic = (
            scenario.drug_context.topic
            if scenario.drug_context
            else "unknown"
        )
        icd_name = (
            scenario.drug_context.icd_name
            if scenario.drug_context
            else None
        )
        self._db.insert(
            scenario_id=scenario.scenario_id,
            topic=topic,
            icd_name=icd_name,
            title=scenario.title,
            difficulty=scenario.educational_metadata.difficulty_level.value,
            data=scenario.model_dump(mode="json"),
            created_at=scenario.created_at or "",
        )
        logger.info("Scenario saved: %s (topic=%s)", scenario.scenario_id, topic)

    def get(self, scenario_id: str) -> Optional[Scenario]:
        raw = self._db.get_by_id(scenario_id)
        if raw is None:
            return None
        return Scenario.model_validate(raw)

    def list_by_topic(self, topic: str) -> List[ScenarioSummary]:
        rows = self._db.list_by_topic(topic)
        return [ScenarioSummary(**r) for r in rows]

    def list_topics(self) -> List[str]:
        return self._db.list_topics()

    def list_topics_with_meta(self) -> List[Dict]:
        """Return list of {icd_code, icd_name, count} for all topics in DB."""
        rows = self._db.list_topics_with_meta()
        result = []
        for r in rows:
            icd_code = r["topic"]
            result.append({
                "id": icd_code.lower().replace(".", "_"),
                "icd_code": icd_code,
                "icd_name": r.get("icd_name") or "",
                "title": r.get("icd_name") or icd_code,
                "count": r["count"],
            })
        return result

    def delete(self, scenario_id: str) -> bool:
        return self._db.delete(scenario_id)

    def count(self) -> int:
        return self._db.count()

    def get_random_by_difficulty(self, topic: str, difficulty: str) -> Optional[Scenario]:
        """Вернуть случайный готовый сценарий из пула по теме и сложности."""
        raw = self._db.get_random_by_topic_difficulty(topic, difficulty)
        if raw is None:
            return None
        return Scenario.model_validate(raw)

    def count_by_topic_difficulty(self, topic: str, difficulty: str) -> int:
        """Количество готовых сценариев в пуле для данной темы и сложности."""
        return self._db.count_by_topic_difficulty(topic, difficulty)

    def get_random(self, topic: str, exclude_ids: list = None) -> Optional[Scenario]:
        """Вернуть случайный готовый сценарий по теме, исключая уже пройденные."""
        if exclude_ids:
            raw = self._db.get_random_excluding(topic, exclude_ids)
        else:
            raw = self._db.get_random_by_topic(topic)
        if raw is None:
            return None
        return Scenario.model_validate(raw)

    def get_ids_by_topic(self, topic: str) -> list:
        """Вернуть все id сценариев по теме."""
        return self._db.get_ids_by_topic(topic)

    def get_random_from_topics(self, topics: list, exclude_ids: list = None) -> Optional[Scenario]:
        """Вернуть случайный сценарий из любого топика в списке, исключая пройденные."""
        raw = self._db.get_random_from_topics(topics, exclude_ids or [])
        if raw is None:
            return None
        return Scenario.model_validate(raw)

    def get_ids_from_topics(self, topics: list) -> list:
        """Вернуть все id сценариев из списка топиков."""
        return self._db.get_ids_from_topics(topics)

    def list_recent(self, n: int = 10) -> List[Dict]:
        """Вернуть N последних сценариев (мета: id, title, difficulty, icd_name, created_at)."""
        return self._db.list_recent(n)

    def count_by_topic(self, topic: str) -> int:
        """Количество готовых сценариев по теме (любой сложности)."""
        return self._db.count_by_topic(topic)


scenario_storage = ScenarioStorage()
