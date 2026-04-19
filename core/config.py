from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    environment: str = Field("development", env="APP_ENV")
    llm_api_type: str = Field("ollama", env="LLM_API_TYPE")
    llm_model: str = Field("qwen2.5:14b", env="LLM_MODEL")
    ollama_base_url: str = Field("http://localhost:11434", env="OLLAMA_BASE_URL")
    llm_endpoint: str = Field("https://llm.example.com/v1/chat", env="LLM_ENDPOINT")
    llm_api_key: str = Field("", env="LLM_API_KEY")
    telegram_bot_token: str = Field("", env="TELEGRAM_BOT_TOKEN")
    gigachat_client_id: str = Field("", env="GIGACHAT_CLIENT_ID")
    gigachat_scope: str = Field("GIGACHAT_API_PERS", env="GIGACHAT_SCOPE")

    # Speech recognition
    speech_recognizer: str = Field("whisper", env="SPEECH_RECOGNIZER")
    whisper_model_size: str = Field("large-v2", env="WHISPER_MODEL_SIZE")
    whisper_device: str = Field("cpu", env="WHISPER_DEVICE")
    whisper_compute_type: str = Field("int8", env="WHISPER_COMPUTE_TYPE")
    whisper_language: str = Field("ru", env="WHISPER_LANGUAGE")

    # Judge LLM — отдельная модель для оценщика (опционально)
    # Если не задан — judge использует основной llm_client (GigaChat)
    judge_llm_api_type: str = Field("", env="JUDGE_LLM_API_TYPE")
    judge_llm_model: str = Field("", env="JUDGE_LLM_MODEL")
    judge_llm_api_key: str = Field("", env="JUDGE_LLM_API_KEY")
    judge_llm_endpoint: str = Field(
        "https://openrouter.ai/api/v1/chat/completions",
        env="JUDGE_LLM_ENDPOINT",
    )

    # Monitoring
    admin_chat_id: str = Field("", env="ADMIN_CHAT_ID")
    metrics_persist_interval_sec: int = Field(300, env="METRICS_PERSIST_INTERVAL_SEC")
    alert_cooldown_sec: int = Field(300, env="ALERT_COOLDOWN_SEC")
    response_time_warn_sec: float = Field(30.0, env="RESPONSE_TIME_WARN_SEC")

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
