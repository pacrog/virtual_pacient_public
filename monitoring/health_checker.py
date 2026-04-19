"""
Async health probes for all system components.

Each probe is independent - one failure does not prevent others from running.
All probes return HealthResult with ok flag, latency, and human-readable detail.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

import httpx

logger = logging.getLogger(__name__)

# Path to SQLite database relative to project root
_DEFAULT_DB_PATH = str(
    Path(__file__).resolve().parents[1] / "database" / "vidal_drugs.db"
)


@dataclass
class HealthResult:
    component: str
    ok: bool
    latency_ms: int
    detail: str


async def check_ollama(base_url: str) -> HealthResult:
    """
    Probe Ollama by listing available models.
    Timeout 5s to fail fast.
    """
    t0 = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{base_url}/api/tags")
            resp.raise_for_status()
        latency = int((time.monotonic() - t0) * 1000)
        model_count = len(resp.json().get("models", []))
        return HealthResult("ollama", True, latency, f"{model_count} models available")
    except httpx.ConnectError:
        latency = int((time.monotonic() - t0) * 1000)
        return HealthResult("ollama", False, latency, "Connection refused")
    except httpx.TimeoutException:
        latency = int((time.monotonic() - t0) * 1000)
        return HealthResult("ollama", False, latency, "Timeout after 5s")
    except Exception as exc:
        latency = int((time.monotonic() - t0) * 1000)
        return HealthResult("ollama", False, latency, str(exc)[:120])


async def check_database(db_path: str = _DEFAULT_DB_PATH) -> HealthResult:
    """
    Probe SQLite by counting drugs. Uses aiosqlite if available, falls back to sync sqlite3.
    """
    t0 = time.monotonic()
    try:
        path = Path(db_path)
        if not path.exists():
            return HealthResult("database", False, 0, f"File not found: {db_path}")

        try:
            import aiosqlite
            async with aiosqlite.connect(db_path) as db:
                cursor = await db.execute("SELECT count(*) FROM drugs")
                row = await cursor.fetchone()
                count = row[0] if row else 0
        except ImportError:
            import sqlite3
            conn = sqlite3.connect(db_path)
            try:
                cur = conn.execute("SELECT count(*) FROM drugs")
                count = cur.fetchone()[0]
            finally:
                conn.close()

        latency = int((time.monotonic() - t0) * 1000)
        return HealthResult("database", True, latency, f"{count} drugs")
    except Exception as exc:
        latency = int((time.monotonic() - t0) * 1000)
        return HealthResult("database", False, latency, str(exc)[:120])


async def check_faiss(dialog_manager: Optional[Any] = None) -> HealthResult:
    """
    Probe FAISS index via the DialogManager's HybridRetriever.
    """
    t0 = time.monotonic()
    try:
        if dialog_manager is None:
            return HealthResult("faiss", False, 0, "DialogManager not initialized")

        retriever = getattr(dialog_manager, "retriever", None)
        if retriever is None:
            return HealthResult("faiss", False, 0, "HybridRetriever not found")

        sem = getattr(retriever, "semantic_retriever", None)
        if sem is None:
            return HealthResult("faiss", False, 0, "SemanticRetriever not found")

        if not getattr(sem, "_initialized", False):
            return HealthResult("faiss", False, 0, "FAISS index not yet built (lazy init — trigger a retrieval first)")

        index = getattr(sem, "_faiss_index", None)
        if index is None:
            return HealthResult("faiss", False, 0, "FAISS index is None")

        n = getattr(index, "ntotal", -1)
        latency = int((time.monotonic() - t0) * 1000)
        return HealthResult("faiss", True, latency, f"{n} vectors indexed")
    except Exception as exc:
        latency = int((time.monotonic() - t0) * 1000)
        return HealthResult("faiss", False, latency, str(exc)[:120])


async def check_telegram_api(token: str) -> HealthResult:
    """
    Probe Telegram API via getMe - lightweight, verifies token validity.
    """
    t0 = time.monotonic()
    try:
        url = f"https://api.telegram.org/bot{token}/getMe"
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
        latency = int((time.monotonic() - t0) * 1000)
        data = resp.json()
        username = data.get("result", {}).get("username", "?")
        return HealthResult("telegram_api", True, latency, f"@{username}")
    except Exception as exc:
        latency = int((time.monotonic() - t0) * 1000)
        return HealthResult("telegram_api", False, latency, str(exc)[:120])


async def run_all_checks(
    ollama_url: str,
    bot_token: str,
    db_path: str = _DEFAULT_DB_PATH,
    dialog_manager: Optional[Any] = None,
) -> List[HealthResult]:
    """
    Run all health probes concurrently and return a list of results.
    """
    results = await asyncio.gather(
        check_ollama(ollama_url),
        check_database(db_path),
        check_faiss(dialog_manager),
        check_telegram_api(bot_token),
    )
    return list(results)
