"""
API endpoints для RAG pipeline.

Предоставляет REST API для тестирования и использования RAG системы.
"""

from typing import List, Optional
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
import logging

from core.config import settings
from rag.pipeline import RAGPipeline
from rag.generator import LLMGenerator

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/rag", tags=["RAG"])

# Глобальный инстанс pipeline (инициализируется при старте)
_pipeline: Optional[RAGPipeline] = None


# ============================================================================
# Pydantic Models для запросов/ответов
# ============================================================================

class Message(BaseModel):
    """Сообщение в диалоге."""
    role: str = Field(..., description="Роль: 'pharmacist' или 'patient'")
    content: str = Field(..., description="Текст сообщения")


class GenerateRequest(BaseModel):
    """Запрос на генерацию ответа пациента."""
    query: str = Field(..., description="Вопрос фармацевта")
    conversation_history: Optional[List[Message]] = Field(
        None,
        description="История диалога"
    )
    top_k: int = Field(5, ge=1, le=20, description="Количество препаратов для retrieval")
    use_rag: bool = Field(True, description="Использовать RAG (иначе baseline)")


class RetrieveRequest(BaseModel):
    """Запрос на retrieval препаратов."""
    query: str = Field(..., description="Поисковый запрос")
    top_k: int = Field(5, ge=1, le=20, description="Количество результатов")


class DrugInfo(BaseModel):
    """Информация о препарате."""
    id: int
    name: str
    score: float


class GenerateResponse(BaseModel):
    """Ответ с генерацией."""
    response: str = Field(..., description="Ответ виртуального пациента")
    retrieved_drugs: List[DrugInfo] = Field(..., description="Использованные препараты")
    model: str = Field(..., description="Модель LLM")
    finish_reason: str = Field(..., description="Причина завершения генерации")
    use_rag: bool = Field(..., description="Был ли использован RAG")


class RetrieveResponse(BaseModel):
    """Ответ с retrieval."""
    drugs: List[DrugInfo] = Field(..., description="Найденные препараты")
    query: str = Field(..., description="Исходный запрос")


class IndexBuildRequest(BaseModel):
    """Запрос на построение индекса."""
    search_query: str = Field(
        "*",
        description="FTS запрос для фильтрации препаратов (* = все)"
    )
    limit: int = Field(10000, ge=100, le=50000, description="Максимум препаратов")
    save_path: Optional[str] = Field(None, description="Путь для сохранения индекса")


class IndexBuildResponse(BaseModel):
    """Ответ на построение индекса."""
    status: str = Field(..., description="Статус операции")
    total_drugs_indexed: int = Field(..., description="Проиндексировано препаратов")
    embedding_dim: int = Field(..., description="Размерность эмбеддингов")


class StatsResponse(BaseModel):
    """Статистика pipeline."""
    is_indexed: bool
    total_drugs_in_db: int
    total_drugs_indexed: int
    embedding_dim: int
    top_k: int


# ============================================================================
# Вспомогательные функции
# ============================================================================

def get_pipeline() -> RAGPipeline:
    """Получить инстанс pipeline (singleton)."""
    global _pipeline
    if _pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="RAG Pipeline не инициализирован. Вызовите /rag/init сначала."
        )
    return _pipeline


# ============================================================================
# API Endpoints
# ============================================================================

@router.post("/init")
async def initialize_pipeline(
    api_type: str = settings.llm_api_type,
    api_key: Optional[str] = None,
    model: str = settings.llm_model
) -> dict:
    """
    Инициализировать RAG pipeline.

    Args:
        api_type: Тип LLM API ('gigachat', 'openai')
        api_key: API ключ для LLM
        model: Название модели

    Returns:
        Статус инициализации
    """
    global _pipeline

    try:
        logger.info(f"Инициализация RAG pipeline: {api_type}, model={model}")

        # Создание LLM generator
        generator = LLMGenerator(
            api_type=api_type,
            api_key=api_key,
            model=model
        ) if api_key else None

        # Создание pipeline
        _pipeline = RAGPipeline(
            generator=generator,
            top_k=5
        )

        return {
            "status": "initialized",
            "api_type": api_type,
            "model": model,
            "has_generator": generator is not None
        }

    except Exception as e:
        logger.error(f"Ошибка инициализации: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/build-index", response_model=IndexBuildResponse)
async def build_index(
    request: IndexBuildRequest,
    background_tasks: BackgroundTasks
) -> IndexBuildResponse:
    """
    Построить FAISS индекс из БД препаратов.

    Процесс может занять несколько минут для больших датасетов.
    """
    pipeline = get_pipeline()

    try:
        logger.info(f"Начало построения индекса: query={request.search_query}, limit={request.limit}")

        stats = pipeline.build_index(
            search_query=request.search_query,
            limit=request.limit,
            save_path=request.save_path
        )

        return IndexBuildResponse(
            status="completed",
            total_drugs_indexed=stats['total_drugs_indexed'],
            embedding_dim=stats['embedding_dim']
        )

    except Exception as e:
        logger.error(f"Ошибка построения индекса: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/load-index")
async def load_index(load_dir: str) -> dict:
    """
    Загрузить ранее сохраненный индекс.

    Args:
        load_dir: Путь к директории с индексом
    """
    pipeline = get_pipeline()

    try:
        logger.info(f"Загрузка индекса из {load_dir}")
        pipeline.load_index(load_dir)

        stats = pipeline.get_stats()

        return {
            "status": "loaded",
            "total_drugs": stats['retriever']['total_drugs'],
            "embedding_dim": stats['embedding_dim']
        }

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Ошибка загрузки индекса: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/retrieve", response_model=RetrieveResponse)
async def retrieve_drugs(request: RetrieveRequest) -> RetrieveResponse:
    """
    Поиск релевантных препаратов (только retrieval, без генерации).

    Useful для отладки и тестирования retrieval компонента.
    """
    pipeline = get_pipeline()

    try:
        drugs, scores = pipeline.retrieve(
            query=request.query,
            top_k=request.top_k
        )

        drug_infos = [
            DrugInfo(id=drug['id'], name=drug['name'], score=score)
            for drug, score in zip(drugs, scores)
        ]

        return RetrieveResponse(
            drugs=drug_infos,
            query=request.query
        )

    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Ошибка retrieval: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/generate", response_model=GenerateResponse)
async def generate_response(request: GenerateRequest) -> GenerateResponse:
    """
    Генерация ответа виртуального пациента (полный RAG цикл).

    Включает retrieval + LLM generation.
    """
    pipeline = get_pipeline()

    if pipeline.generator is None:
        raise HTTPException(
            status_code=400,
            detail="LLM Generator не настроен. Добавьте API ключ при инициализации."
        )

    try:
        # Конвертация истории диалога
        conversation_history = None
        if request.conversation_history:
            conversation_history = [
                {"role": msg.role, "content": msg.content}
                for msg in request.conversation_history
            ]

        # Генерация
        if request.use_rag:
            result = await pipeline.generate(
                query=request.query,
                conversation_history=conversation_history,
                top_k=request.top_k
            )
        else:
            # Baseline без RAG
            result = await pipeline.generate_baseline(
                query=request.query,
                conversation_history=conversation_history
            )
            result['retrieved_drugs'] = []
            result['scores'] = []

        # Формирование ответа
        drug_infos = [
            DrugInfo(id=d['id'], name=d['name'], score=d['score'])
            for d in result.get('retrieved_drugs', [])
        ]

        return GenerateResponse(
            response=result['response'],
            retrieved_drugs=drug_infos,
            model=result['model'],
            finish_reason=result['finish_reason'],
            use_rag=request.use_rag
        )

    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Ошибка генерации: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats", response_model=StatsResponse)
async def get_stats() -> StatsResponse:
    """Получить статистику RAG pipeline."""
    pipeline = get_pipeline()

    try:
        stats = pipeline.get_stats()

        return StatsResponse(
            is_indexed=stats['is_indexed'],
            total_drugs_in_db=stats['database'].get('total_drugs', 0),
            total_drugs_indexed=stats['retriever'].get('total_drugs', 0),
            embedding_dim=stats['embedding_dim'],
            top_k=stats['top_k']
        )

    except Exception as e:
        logger.error(f"Ошибка получения статистики: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health")
async def health_check() -> dict:
    """Health check endpoint."""
    global _pipeline

    return {
        "status": "ok",
        "pipeline_initialized": _pipeline is not None,
        "pipeline_indexed": _pipeline._is_indexed if _pipeline else False
    }
