from __future__ import annotations

from typing import Any, Optional

try:  # pragma: no cover - optional dependency
    import aioredis
except ImportError:  # pragma: no cover
    aioredis = None  # type: ignore

from core.config import settings
from models.schemas import LessonSessionState


class LessonStateMachine:
    def __init__(self, redis_dsn: Optional[str] = None) -> None:
        self._dsn = redis_dsn or ""
        self._redis: Optional[Any] = None

    async def connect(self) -> None:
        if self._redis is None:
            if aioredis:
                self._redis = await aioredis.from_url(self._dsn, decode_responses=True)
            else:
                self._redis = _InMemoryRedis()

    async def save(self, state: LessonSessionState) -> None:
        await self.connect()
        assert self._redis
        await self._redis.set(self._key(state.session_id), state.json())

    async def load(self, session_id: str) -> Optional[LessonSessionState]:
        await self.connect()
        assert self._redis
        data = await self._redis.get(self._key(session_id))
        if not data:
            return None
        return LessonSessionState.parse_raw(data)

    async def delete(self, session_id: str) -> None:
        await self.connect()
        assert self._redis
        user_id = await self._redis.get(self._user_key_by_session(session_id))
        await self._redis.delete(self._key(session_id))
        await self._redis.delete(self._user_key_by_session(session_id))
        if user_id:
            await self._redis.delete(self._user_key(user_id))

    @staticmethod
    def _key(session_id: str) -> str:
        return f"lesson:{session_id}"

    async def bind_user(self, user_id: str, session_id: str) -> None:
        await self.connect()
        assert self._redis
        await self._redis.set(self._user_key(user_id), session_id)
        await self._redis.set(self._user_key_by_session(session_id), user_id)

    async def get_session_for_user(self, user_id: str) -> Optional[str]:
        await self.connect()
        assert self._redis
        return await self._redis.get(self._user_key(user_id))

    async def clear_user(self, user_id: str) -> None:
        await self.connect()
        assert self._redis
        session_id = await self._redis.get(self._user_key(user_id))
        await self._redis.delete(self._user_key(user_id))
        if session_id:
            await self._redis.delete(self._user_key_by_session(session_id))

    @staticmethod
    def _user_key(user_id: str) -> str:
        return f"user_session:{user_id}"

    @staticmethod
    def _user_key_by_session(session_id: str) -> str:
        return f"session_user:{session_id}"


state_machine = LessonStateMachine()


class _InMemoryRedis:
    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    async def set(self, key: str, value: str) -> None:
        self._store[key] = value

    async def get(self, key: str) -> Optional[str]:
        return self._store.get(key)

    async def delete(self, key: str) -> None:
        self._store.pop(key, None)
