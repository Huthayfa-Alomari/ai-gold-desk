"""LLM provider routing: Ollama, OpenAI-compatible endpoints and TradingAgents.

Design goals (spec section 7):
- One place that decides which model answers quick vs deep calls.
- Ollama runs locally on the user's machine (Windows); it is never downloaded,
  installed or started by this code. If it is absent, routing fails over
  gracefully to the next provider.
- Secrets come only from environment variables and are never logged.
- Every response is validated against a pydantic schema before use, with
  retry-with-backoff and a fallback chain.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field

import requests
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)
DEFAULT_TIMEOUT_S = 60
DEFAULT_RETRIES = 2


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    base_url: str
    quick_model: str
    deep_model: str
    api_key_env: str = ""
    timeout_s: int = DEFAULT_TIMEOUT_S
    retries: int = DEFAULT_RETRIES
    headers: dict = field(default_factory=dict)

    def resolved_headers(self) -> dict:
        headers = dict(self.headers)
        key = os.getenv(self.api_key_env, "") if self.api_key_env else ""
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers


def default_providers() -> list[ProviderSpec]:
    """Built-in chain: local Ollama first (free, private), then any
    OpenAI-compatible endpoint configured via environment variables."""
    providers = []
    ollama = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    providers.append(ProviderSpec(
        name="ollama", base_url=ollama.rstrip("/"),
        quick_model=os.getenv("OLLAMA_QUICK_MODEL", "qwen2.5:7b-instruct"),
        deep_model=os.getenv("OLLAMA_DEEP_MODEL", "qwen2.5:14b-instruct"),
    ))
    compat_url = os.getenv("OPENAI_COMPAT_BASE_URL", "")
    compat_key = os.getenv("OPENAI_COMPAT_API_KEY", "")
    if compat_url and compat_key:
        providers.append(ProviderSpec(
            name="openai_compatible", base_url=compat_url.rstrip("/"),
            quick_model=os.getenv("OPENAI_COMPAT_QUICK_MODEL", "gpt-4o-mini"),
            deep_model=os.getenv("OPENAI_COMPAT_DEEP_MODEL", "gpt-4o"),
            api_key_env="OPENAI_COMPAT_API_KEY",
        ))
    return providers


class ModelRouter:
    """Routes chat completions across providers with retries and fallback."""

    def __init__(self, providers: list[ProviderSpec] | None = None, transport=None,
                 sleep=None):
        self.providers = providers if providers is not None else default_providers()
        # transport(session, method, url, headers, payload, timeout) -> (status, body)
        self._transport = transport or self._requests_transport
        self._sleep = sleep or time.sleep

    @staticmethod
    def _requests_transport(session, method, url, headers, payload, timeout):
        response = session.request(method, url, headers=headers, json=payload, timeout=timeout)
        return response.status_code, response.text

    def health(self) -> dict[str, bool]:
        """A provider is healthy when /models answers."""
        status = {}
        session = requests.Session()
        for spec in self.providers:
            url = f"{spec.base_url}/models"
            try:
                code, _ = self._transport(session, "GET", url, spec.resolved_headers(), None,
                                          spec.timeout_s)
                status[spec.name] = code == 200
            except Exception:
                status[spec.name] = False
        return status

    def _chat(self, spec: ProviderSpec, model: str, messages: list[dict]) -> str | None:
        url = f"{spec.base_url}/chat/completions"
        payload = {"model": model,
                   "messages": messages,
                   "temperature": 0.2,
                   "stream": False}
        session = requests.Session()
        for attempt in range(spec.retries + 1):
            try:
                code, body = self._transport(session, "POST", url, spec.resolved_headers(),
                                             payload, spec.timeout_s)
            except Exception as exc:  # network error -> retry, then next provider
                logger.info("provider %s unreachable (attempt %d): %s",
                            spec.name, attempt + 1, type(exc).__name__)
                self._sleep(min(2 ** attempt, 8))
                continue
            if code == 200:
                try:
                    return json.loads(body)["choices"][0]["message"]["content"]
                except (KeyError, IndexError, ValueError):
                    logger.info("provider %s returned a malformed body", spec.name)
                    return None
            # 4xx other than auth -> do not retry; 5xx/429 -> retry with backoff
            if 400 <= code < 500 and code not in (408, 429):
                logger.info("provider %s rejected the request (HTTP %d)", spec.name, code)
                return None
            self._sleep(min(2 ** attempt, 8))
        return None

    def complete(self, tier: str, messages: list[dict]) -> tuple[str, str] | None:
        """Returns (provider_name, text) or None when every provider failed."""
        for spec in self.providers:
            model = spec.quick_model if tier == "quick" else spec.deep_model
            content = self._chat(spec, model, messages)
            if content is not None:
                return spec.name, content
        return None

    def _tier_client(self, tier: str):
        router = self

        class StructuredRunner:
            def __init__(self, schema: type[BaseModel]):
                self.schema = schema

            def invoke(self, prompt: str):
                return router._structured_invoke(tier, prompt, self.schema)

        class Client:
            def with_structured_output(self, schema: type[BaseModel]) -> StructuredRunner:
                return StructuredRunner(schema)

        return Client()

    def client(self, tier: str):
        """Committee-compatible client: .with_structured_output(schema).invoke(prompt)."""
        if tier not in {"quick", "deep"}:
            raise ValueError("tier must be 'quick' or 'deep'")
        return self._tier_client(tier)

    def _structured_invoke(self, tier: str, prompt: str, schema: type[BaseModel]) -> BaseModel:
        messages = [
            {"role": "system", "content": (
                "You are a precise trading analyst. Reply ONLY with a single JSON "
                f"object matching this schema: {json.dumps(schema.model_json_schema()['properties'], ensure_ascii=False)}. "
                "No prose, no markdown fences, JSON only.")},
            {"role": "user", "content": prompt},
        ]
        outcome = self.complete(tier, messages)
        if outcome is None:
            raise RuntimeError(f"no provider could serve tier '{tier}'")
        _provider, content = outcome
        return self._parse(content, schema)

    @staticmethod
    def _parse(content: str, schema: type[BaseModel]) -> BaseModel:
        text = content.strip()
        if text.startswith("```"):
            text = text.strip("` \n")
            if text.startswith("json"):
                text = text[4:]
        try:
            return schema.model_validate_json(text)
        except ValidationError:
            # Second chance: extract the first JSON object in the reply.
            start, end = text.find("{"), text.rfind("}")
            if start >= 0 and end > start:
                return schema.model_validate_json(text[start:end + 1])
            raise
