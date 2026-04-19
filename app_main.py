from __future__ import annotations

from typing import Dict

from fastapi import FastAPI

from core.config import settings
from routers.lesson import router as lesson_router
from routers.rag import router as rag_router
from routers.scenarios import router as scenarios_router


def create_app() -> FastAPI:
    app = FastAPI(
        title="Virtual Pharmacist Trainer",
        version="0.3.0",
        description="RAG-based virtual patient training system with pre-generated scenarios"
    )
    app.include_router(lesson_router, prefix="/api/v1")
    app.include_router(rag_router, prefix="/api/v1")
    app.include_router(scenarios_router, prefix="/api/v1")
    return app


app = create_app()


@app.get("/health", tags=["health"])
async def healthcheck() -> Dict[str, str]:
    return {"status": "ok", "env": settings.environment}
