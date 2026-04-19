"""
SessionManager - управление пользовательскими сессиями диалогов.

Функциональность:
- Хранение истории диалогов для каждого пользователя
- Управление текущим сценарием
- Сохранение/восстановление состояния сессии
- Статистика по сессиям
"""

import logging
from typing import Dict, List, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime
import json
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class SessionState:
    """Состояние сессии пользователя."""
    user_id: str
    scenario_id: str
    dialog_history: List[Dict] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    last_updated: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict = field(default_factory=dict)

    def add_turn(self, role: str, text: str):
        """Добавить реплику в историю диалога."""
        self.dialog_history.append({
            'role': role,
            'text': text,
            'timestamp': datetime.now().isoformat()
        })
        self.last_updated = datetime.now().isoformat()

    def get_history_as_turns(self) -> List:
        """Получить историю в формате DialogTurn."""
        from core.dialog_manager import DialogTurn
        return [
            DialogTurn(
                role=turn['role'],
                text=turn['text'],
                timestamp=turn.get('timestamp')
            )
            for turn in self.dialog_history
        ]

    def to_dict(self) -> Dict:
        """Конвертировать в словарь для сериализации."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> 'SessionState':
        """Создать из словаря."""
        return cls(**data)


class SessionManager:
    """
    Менеджер сессий пользователей.

    Функциональность:
    - Создание и удаление сессий
    - Добавление реплик в историю
    - Получение истории диалога
    - Смена сценария
    - Персистентность (сохранение на диск)
    """

    def __init__(self, sessions_dir: Optional[Path] = None):
        """
        Инициализация SessionManager.

        Args:
            sessions_dir: Директория для сохранения сессий (если None - только в памяти)
        """
        self.sessions: Dict[str, SessionState] = {}
        self.sessions_dir = Path(sessions_dir) if sessions_dir else None

        if self.sessions_dir:
            self.sessions_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"SessionManager инициализирован с хранилищем: {self.sessions_dir}")
        else:
            logger.info("SessionManager инициализирован (только в памяти)")

    def create_session(
        self,
        user_id: str,
        scenario_id: str,
        metadata: Optional[Dict] = None
    ) -> SessionState:
        """
        Создать новую сессию для пользователя.

        Args:
            user_id: ID пользователя (например, Telegram user_id)
            scenario_id: ID сценария
            metadata: Дополнительные метаданные

        Returns:
            Созданная сессия
        """
        session = SessionState(
            user_id=user_id,
            scenario_id=scenario_id,
            metadata=metadata or {}
        )

        self.sessions[user_id] = session

        logger.info(f"Создана сессия для user_id={user_id}, scenario={scenario_id}")

        # Сохраняем на диск если включено
        if self.sessions_dir:
            self._save_session(session)

        return session

    def get_session(self, user_id: str) -> Optional[SessionState]:
        """
        Получить сессию пользователя.

        Args:
            user_id: ID пользователя

        Returns:
            SessionState или None если сессия не найдена
        """
        # Проверяем в памяти
        if user_id in self.sessions:
            return self.sessions[user_id]

        # Пытаемся загрузить с диска
        if self.sessions_dir:
            session = self._load_session(user_id)
            if session:
                self.sessions[user_id] = session
                return session

        return None

    def add_student_message(self, user_id: str, text: str) -> bool:
        """
        Добавить сообщение студента в историю.

        Args:
            user_id: ID пользователя
            text: Текст сообщения

        Returns:
            True если успешно, False если сессия не найдена
        """
        session = self.get_session(user_id)
        if not session:
            logger.warning(f"Сессия не найдена для user_id={user_id}")
            return False

        session.add_turn(role='student', text=text)

        # Сохраняем изменения
        if self.sessions_dir:
            self._save_session(session)

        return True

    def add_patient_message(self, user_id: str, text: str) -> bool:
        """
        Добавить сообщение пациента в историю.

        Args:
            user_id: ID пользователя
            text: Текст сообщения

        Returns:
            True если успешно, False если сессия не найдена
        """
        session = self.get_session(user_id)
        if not session:
            logger.warning(f"Сессия не найдена для user_id={user_id}")
            return False

        session.add_turn(role='patient', text=text)

        # Сохраняем изменения
        if self.sessions_dir:
            self._save_session(session)

        return True

    def get_dialog_history(self, user_id: str) -> List:
        """
        Получить историю диалога в формате DialogTurn.

        Args:
            user_id: ID пользователя

        Returns:
            Список DialogTurn
        """
        session = self.get_session(user_id)
        if not session:
            return []

        return session.get_history_as_turns()

    def change_scenario(self, user_id: str, new_scenario_id: str) -> bool:
        """
        Сменить сценарий (очищает историю диалога).

        Args:
            user_id: ID пользователя
            new_scenario_id: ID нового сценария

        Returns:
            True если успешно
        """
        session = self.get_session(user_id)
        if not session:
            logger.warning(f"Сессия не найдена для user_id={user_id}")
            return False

        session.scenario_id = new_scenario_id
        session.dialog_history = []
        session.last_updated = datetime.now().isoformat()

        logger.info(f"Сценарий изменён для user_id={user_id}: {new_scenario_id}")

        # Сохраняем изменения
        if self.sessions_dir:
            self._save_session(session)

        return True

    def clear_session(self, user_id: str) -> bool:
        """
        Очистить сессию пользователя (удалить).

        Args:
            user_id: ID пользователя

        Returns:
            True если успешно
        """
        if user_id in self.sessions:
            del self.sessions[user_id]

        # Удаляем с диска
        if self.sessions_dir:
            session_file = self.sessions_dir / f"{user_id}.json"
            if session_file.exists():
                session_file.unlink()

        logger.info(f"Сессия удалена для user_id={user_id}")
        return True

    def get_active_sessions_count(self) -> int:
        """
        Получить количество активных сессий.

        Returns:
            Количество сессий
        """
        return len(self.sessions)

    def list_sessions(self) -> List[Dict]:
        """
        Получить список всех сессий (краткая информация).

        Returns:
            Список словарей с информацией о сессиях
        """
        sessions_info = []

        for user_id, session in self.sessions.items():
            sessions_info.append({
                'user_id': user_id,
                'scenario_id': session.scenario_id,
                'dialog_turns': len(session.dialog_history),
                'created_at': session.created_at,
                'last_updated': session.last_updated
            })

        return sessions_info

    # =========================================================================
    # ПЕРСИСТЕНТНОСТЬ (сохранение/загрузка с диска)
    # =========================================================================

    def _save_session(self, session: SessionState):
        """
        Сохранить сессию на диск.

        Args:
            session: Объект сессии
        """
        if not self.sessions_dir:
            return

        session_file = self.sessions_dir / f"{session.user_id}.json"

        try:
            with open(session_file, 'w', encoding='utf-8') as f:
                json.dump(session.to_dict(), f, ensure_ascii=False, indent=2)

            logger.debug(f"Сессия сохранена: {session_file}")

        except Exception as e:
            logger.error(f"Ошибка сохранения сессии {session.user_id}: {e}")

    def _load_session(self, user_id: str) -> Optional[SessionState]:
        """
        Загрузить сессию с диска.

        Args:
            user_id: ID пользователя

        Returns:
            SessionState или None
        """
        if not self.sessions_dir:
            return None

        session_file = self.sessions_dir / f"{user_id}.json"

        if not session_file.exists():
            return None

        try:
            with open(session_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            session = SessionState.from_dict(data)

            logger.debug(f"Сессия загружена: {session_file}")

            return session

        except Exception as e:
            logger.error(f"Ошибка загрузки сессии {user_id}: {e}")
            return None

    def save_all_sessions(self):
        """Сохранить все активные сессии на диск."""
        if not self.sessions_dir:
            logger.warning("Сохранение на диск отключено (sessions_dir=None)")
            return

        for session in self.sessions.values():
            self._save_session(session)

        logger.info(f"Сохранено сессий: {len(self.sessions)}")

    def load_all_sessions(self):
        """Загрузить все сессии с диска."""
        if not self.sessions_dir:
            logger.warning("Загрузка с диска отключена (sessions_dir=None)")
            return

        if not self.sessions_dir.exists():
            logger.info(f"Директория сессий не найдена: {self.sessions_dir}")
            return

        loaded_count = 0

        for session_file in self.sessions_dir.glob('*.json'):
            user_id = session_file.stem

            try:
                with open(session_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                session = SessionState.from_dict(data)
                self.sessions[user_id] = session
                loaded_count += 1

            except Exception as e:
                logger.error(f"Ошибка загрузки {session_file}: {e}")

        logger.info(f"Загружено сессий с диска: {loaded_count}")


# =============================================================================
# ПРИМЕР ИСПОЛЬЗОВАНИЯ
# =============================================================================

if __name__ == '__main__':
    # Инициализация (с сохранением на диск)
    sessions_dir = Path(__file__).parent.parent / 'data' / 'sessions'
    manager = SessionManager(sessions_dir=sessions_dir)

    print("=== SessionManager Тест ===\n")

    # Создание сессии
    print("1. Создание сессии")
    session = manager.create_session(
        user_id='test_user_123',
        scenario_id='orvi_001',
        metadata={'platform': 'telegram'}
    )
    print(f"   Создана: user_id={session.user_id}, scenario={session.scenario_id}\n")

    # Добавление реплик
    print("2. Добавление реплик")
    manager.add_student_message('test_user_123', 'Здравствуйте! Чем могу помочь?')
    manager.add_patient_message('test_user_123', 'Здравствуйте, у меня температура.')
    manager.add_student_message('test_user_123', 'Как давно?')
    manager.add_patient_message('test_user_123', 'Со вчерашнего вечера.')
    print(f"   Добавлено реплик: {len(session.dialog_history)}\n")

    # Получение истории
    print("3. История диалога:")
    history = manager.get_dialog_history('test_user_123')
    for turn in history:
        print(f"   {turn.role}: {turn.text}")

    # Статистика
    print(f"\n4. Активных сессий: {manager.get_active_sessions_count()}")

    # Сохранение
    print("\n5. Сохранение всех сессий на диск...")
    manager.save_all_sessions()

    # Очистка памяти и загрузка с диска
    print("\n6. Очистка памяти и загрузка с диска...")
    manager.sessions.clear()
    manager.load_all_sessions()
    print(f"   Загружено сессий: {manager.get_active_sessions_count()}")

    # Проверка восстановленной сессии
    restored = manager.get_session('test_user_123')
    if restored:
        print(f"   Восстановлена: {restored.scenario_id}, реплик: {len(restored.dialog_history)}")

    print("\n=== Тест завершён ===")
