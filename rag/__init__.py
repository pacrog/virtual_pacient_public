"""
RAG (Retrieval-Augmented Generation) Pipeline for Virtual Patient Bot.

Реализация RAG-пайплайна согласно пункту 6.2 отчета НИР:
- Vectorization: sentence-transformers (all-MiniLM-L6-v2, 384-dim)
- Vector store: FAISS для semantic search
- Retrieval: top-K релевантных препаратов
- Generation: LLM с контекстом из БД Видаль
"""

from .pipeline import RAGPipeline
from .vectorizer import DrugVectorizer
from .retriever import FAISSRetriever
from .generator import LLMGenerator

__all__ = [
    "RAGPipeline",
    "DrugVectorizer",
    "FAISSRetriever",
    "LLMGenerator",
]
