from __future__ import annotations

import base64
import logging
import time
import uuid as _uuid
from typing import Any, Dict, Optional

import httpx

from .config import settings

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(
        self,
        endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
        api_type: Optional[str] = None,
        model: Optional[str] = None,
        ollama_base_url: Optional[str] = None,
    ) -> None:
        self._endpoint = endpoint or settings.llm_endpoint
        self._api_key = api_key or settings.llm_api_key
        self._api_type = api_type or settings.llm_api_type
        self._model = model or settings.llm_model
        self._ollama_base_url = ollama_base_url or settings.ollama_base_url

        self._gc_oauth_token: Optional[str] = None
        self._gc_oauth_ts: float = 0.0
        self._gc_token_ttl: float = 25 * 60  # refresh 5 min before 30 min expiry

    @staticmethod
    def _build_messages(system_prompt: str, user_prompt: str) -> list:
        return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]

    def _reset_oauth_token(self) -> None:
        self._gc_oauth_token = None
        self._gc_oauth_ts = 0.0

    async def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 10,
    ) -> str:
        """Plain-text completion — no JSON schema, no format instructions.

        Used for short classification tasks (intent detection, LLM-as-Judge labels)
        where the expected output is a single word or short phrase.
        """
        if self._api_type == "gigachat":
            return await self._complete_text_gigachat(system_prompt, user_prompt, max_tokens)
        if self._api_type == "ollama":
            return await self._complete_text_ollama(system_prompt, user_prompt, max_tokens)
        return await self._complete_text_openai(system_prompt, user_prompt, max_tokens)

    async def _complete_text_gigachat(
        self, system_prompt: str, user_prompt: str, max_tokens: int,
        _retried: bool = False,
    ) -> str:
        endpoint = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"
        payload = {
            "model": self._model,
            "messages": self._build_messages(system_prompt, user_prompt),
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        headers = await self._get_gigachat_headers()
        try:
            async with httpx.AsyncClient(timeout=30.0, verify=False) as client:
                resp = await client.post(endpoint, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (400, 401) and not _retried:
                self._reset_oauth_token()
                return await self._complete_text_gigachat(
                    system_prompt, user_prompt, max_tokens, _retried=True
                )
            raise

    async def _complete_text_ollama(
        self, system_prompt: str, user_prompt: str, max_tokens: int,
    ) -> str:
        payload = {
            "model": self._model,
            "messages": self._build_messages(system_prompt, user_prompt),
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": max_tokens},
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self._ollama_base_url}/api/chat", json=payload
            )
            resp.raise_for_status()
            return resp.json()["message"]["content"].strip()

    async def _complete_text_openai(
        self, system_prompt: str, user_prompt: str, max_tokens: int,
    ) -> str:
        payload = {
            "model": self._model,
            "messages": self._build_messages(system_prompt, user_prompt),
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        headers = {"Authorization": f"Bearer {self._api_key}"}
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(self._endpoint, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Dict[str, Any],
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        if self._api_type == "ollama":
            return await self._complete_ollama(system_prompt, user_prompt, schema, max_tokens)
        if self._api_type == "gigachat":
            return await self._complete_gigachat(system_prompt, user_prompt, schema, max_tokens=max_tokens)
        if self._api_type == "openrouter":
            return await self._complete_openrouter(system_prompt, user_prompt, schema, max_tokens)
        return await self._complete_openai(system_prompt, user_prompt, schema)

    async def _complete_ollama(
        self, system_prompt: str, user_prompt: str, schema: Dict[str, Any],
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        payload = {
            "model": self._model,
            "messages": self._build_messages(system_prompt, user_prompt),
            "format": schema.get("schema", schema),
            "stream": False,
            "options": {"temperature": 0.7, "num_predict": max_tokens or 1500},
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                f"{self._ollama_base_url}/api/chat",
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        return data["message"]["content"]

    async def _complete_gigachat(
        self, system_prompt: str, user_prompt: str, schema: Dict[str, Any],
        _retried: bool = False, max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        endpoint = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"

        # GigaChat не поддерживает json_schema напрямую --
        # просим вернуть JSON в промпте, парсим ответ
        payload = {
            "model": self._model,
            "messages": self._build_messages(system_prompt + "\nОтветь строго в формате JSON.", user_prompt),
            "temperature": 0.7,
            "max_tokens": max_tokens or 1500,
        }

        headers = await self._get_gigachat_headers()

        try:
            async with httpx.AsyncClient(timeout=60.0, verify=False) as client:
                resp = await client.post(endpoint, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
            choice = data["choices"][0]
            content = choice["message"]["content"]
            if choice.get("finish_reason") == "length":
                logger.warning(
                    "GigaChat truncated response (finish_reason=length) — "
                    "trying to parse partial content before raising"
                )
                # Attempt to salvage partial JSON before giving up
                text = str(content)
                start, end = text.find("{"), text.rfind("}")
                if start != -1 and end > start:
                    import json as _json
                    try:
                        _json.loads(text[start:end + 1])
                        logger.info("Partial GigaChat response parsed successfully")
                        return content
                    except _json.JSONDecodeError:
                        pass
                raise RuntimeError(
                    "GigaChat обрезал ответ (finish_reason=length) — "
                    "используйте GigaChat-Pro или сократите промпт"
                )
            return content
        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            if status in (400, 401) and not _retried:
                logger.warning("GigaChat %d -- resetting OAuth token and retrying", status)
                self._reset_oauth_token()
                return await self._complete_gigachat(
                    system_prompt, user_prompt, schema, _retried=True, max_tokens=max_tokens,
                )
            raise

    async def _get_gigachat_headers(self) -> Dict[str, str]:
        token_expired = (
            not self._gc_oauth_token
            or (time.monotonic() - self._gc_oauth_ts) > self._gc_token_ttl
        )
        if token_expired:
            logger.info("GigaChat OAuth: obtaining new token")
            self._gc_oauth_token = await self._get_gigachat_token()
            self._gc_oauth_ts = time.monotonic()
        return {
            "Authorization": f"Bearer {self._gc_oauth_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def _get_gigachat_token(self) -> str:
        token_url = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
        client_id = settings.gigachat_client_id
        client_secret = self._api_key or ""
        scope = settings.gigachat_scope

        credentials = f"{client_id}:{client_secret}".encode("utf-8")
        encoded = base64.b64encode(credentials).decode("ascii")

        headers = {
            "Authorization": f"Basic {encoded}",
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
            "RqUID": str(_uuid.uuid4()),
        }

        async with httpx.AsyncClient(timeout=30.0, verify=False) as client:
            resp = await client.post(token_url, headers=headers, data={"scope": scope})
            resp.raise_for_status()
            return resp.json().get("access_token")

    async def _complete_openrouter(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Dict[str, Any],
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """OpenRouter — OpenAI-compatible endpoint с поддержкой json_schema."""
        payload: Dict[str, Any] = {
            "model": self._model,
            "messages": self._build_messages(system_prompt, user_prompt),
            "response_format": {"type": "json_schema", "json_schema": schema},
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/mipt-virtual-patient",
            "X-Title": "MIPT Virtual Patient",
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(self._endpoint, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            return content[0]["text"]
        return content

    async def _complete_openai(self, system_prompt: str, user_prompt: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        payload = {
            "model": self._model,
            "response_format": {"type": "json_schema", "json_schema": schema},
            "messages": self._build_messages(system_prompt, user_prompt),
        }
        headers = {"Authorization": f"Bearer {self._api_key}"}
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(self._endpoint, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            return content[0]["text"]  # type: ignore[return-value]
        return content


llm_client = LLMClient()
