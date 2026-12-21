"""LLM providers behind one small interface: Ollama (local) and any
OpenAI-compatible chat-completions endpoint. Credentials come from settings
(environment) only."""
from __future__ import annotations

import json
import re
import time
from functools import lru_cache
from typing import Protocol

import httpx

from app.core.config import Settings, get_settings
from app.core.logging import get_logger, log_event

logger = get_logger(__name__)
Message = dict[str, str]


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    provider: str
    model: str

    def chat(self, messages: list[Message], *, json_mode: bool = False,
             temperature: float | None = None, max_tokens: int | None = None) -> str: ...

    def is_available(self) -> bool: ...


class _BaseClient:
    provider = "base"

    def __init__(self, settings: Settings, model: str) -> None:
        self.settings = settings
        self.model = model
        self._http = httpx.Client(timeout=settings.llm_timeout_s)

    def _post(self, url: str, payload: dict, headers: dict | None = None) -> dict:
        started = time.perf_counter()
        try:
            response = self._http.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"{self.provider} returned HTTP {exc.response.status_code}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMError(f"{self.provider} request failed: {type(exc).__name__}") from exc
        log_event(logger, "llm_call", provider=self.provider, model=self.model,
                  llm_ms=round((time.perf_counter() - started) * 1000))
        return data


class OllamaClient(_BaseClient):
    provider = "ollama"

    def chat(self, messages, *, json_mode=False, temperature=None, max_tokens=None) -> str:
        s = self.settings
        payload = {
            "model": self.model, "messages": messages, "stream": False,
            "think": False,  # answers only; no hidden reasoning tokens
            "keep_alive": "30m",
            "options": {
                "temperature": s.llm_temperature if temperature is None else temperature,
                "num_ctx": s.llm_context_tokens,
                "num_predict": max_tokens or s.llm_max_output_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"
        data = self._post(f"{s.ollama_base_url.rstrip('/')}/api/chat", payload)
        return (data.get("message") or {}).get("content", "").strip()

    def is_available(self) -> bool:
        try:
            tags = self._http.get(f"{self.settings.ollama_base_url.rstrip('/')}/api/tags", timeout=5)
            names = {m.get("name", "") for m in tags.json().get("models", [])}
            return self.model in names or f"{self.model}:latest" in names
        except Exception:
            return False


class OpenAICompatibleClient(_BaseClient):
    provider = "openai"

    def _headers(self) -> dict:
        key = self.settings.openai_api_key
        return {"Authorization": f"Bearer {key}"} if key else {}

    def chat(self, messages, *, json_mode=False, temperature=None, max_tokens=None) -> str:
        s = self.settings
        payload = {
            "model": self.model, "messages": messages,
            "temperature": s.llm_temperature if temperature is None else temperature,
            "max_tokens": max_tokens or s.llm_max_output_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = self._post(f"{s.openai_base_url.rstrip('/')}/chat/completions", payload, self._headers())
        try:
            return (data["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("openai-compatible endpoint returned an unexpected payload") from exc

    def is_available(self) -> bool:
        try:
            r = self._http.get(f"{self.settings.openai_base_url.rstrip('/')}/models",
                               headers=self._headers(), timeout=5)
            return r.status_code == 200
        except Exception:
            return False


def build_client(provider: str, model: str, settings: Settings | None = None) -> LLMClient:
    settings = settings or get_settings()
    if provider == "ollama":
        return OllamaClient(settings, model)
    if provider in ("openai", "openai_compatible"):
        return OpenAICompatibleClient(settings, model)
    raise ValueError(f"Unknown LLM provider '{provider}' (use 'ollama' or 'openai')")


@lru_cache
def get_llm() -> LLMClient:
    s = get_settings()
    return build_client(s.llm_provider, s.llm_model, s)


@lru_cache
def get_validator_llm() -> LLMClient:
    """Model for the LLM-judged validation step. Falls back to the generator's
    provider/model when no separate validator model is configured."""
    s = get_settings()
    return build_client(s.validator_llm_provider or s.llm_provider,
                        s.validator_llm_model or s.llm_model, s)


def parse_json(text: str) -> dict:
    """Parses a JSON object from model output, tolerating code fences and stray prose."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise LLMError("model did not return JSON") from None
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise LLMError("model returned malformed JSON") from exc
    if not isinstance(value, dict):
        raise LLMError("model returned JSON that is not an object")
    return value


def chat_json(client: LLMClient, messages: list[Message], **kwargs) -> dict:
    return parse_json(client.chat(messages, json_mode=True, temperature=0.0, **kwargs))
