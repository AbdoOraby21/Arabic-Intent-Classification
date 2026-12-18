"""LLM provider abstraction, registry and classification aggregation.

The API never fabricates model output. When no provider is configured the
dependency layer raises ``LLMNotConfiguredError`` which is mapped to HTTP 503.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import httpx

from app.core.config import Settings

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Base error for LLM related failures."""


class LLMNotConfiguredError(LLMError):
    """Raised when no usable LLM provider is configured."""


class LLMRequestError(LLMError):
    """Raised when the provider cannot be reached or returns an error."""


class LLMOutputError(LLMError):
    """Raised when the provider output cannot be interpreted."""


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    model_id: str
    latency_ms: float


@dataclass(frozen=True, slots=True)
class ParsedIntent:
    intent: str
    explanation_ar: str


@dataclass(frozen=True, slots=True)
class ClassificationResult:
    intent: str
    confidence: float | None
    confidence_method: str | None
    explanation_ar: str
    model_id: str
    samples: int


class LLMProvider(Protocol):
    name: str
    model_id: str

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse: ...


ProviderFactory = Callable[[Settings], LLMProvider]
_PROVIDERS: dict[str, ProviderFactory] = {}


def register_provider(name: str, factory: ProviderFactory) -> None:
    """Register a provider factory so new backends can be plugged in."""
    _PROVIDERS[name] = factory


def available_providers() -> list[str]:
    return sorted(_PROVIDERS)


def create_provider(settings: Settings) -> LLMProvider:
    if not settings.llm_base_url or not settings.llm_model:
        raise LLMNotConfiguredError(
            "The LLM provider is not configured. Set LLM_BASE_URL and LLM_MODEL "
            "(and LLM_API_KEY when the provider requires authentication)."
        )
    factory = _PROVIDERS.get(settings.llm_provider)
    if factory is None:
        raise LLMNotConfiguredError(
            f"Unsupported LLM provider '{settings.llm_provider}'. "
            f"Available providers: {', '.join(available_providers()) or 'none'}."
        )
    return factory(settings)


class OpenAICompatibleProvider:
    """Provider for OpenAI-compatible chat completion APIs.

    Works with OpenAI, Hugging Face Text Generation Inference (TGI), vLLM,
    Ollama (``/v1``) and other compatible servers.
    """

    name = "openai_compatible"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_id = model
        self._api_key = api_key
        self._timeout = timeout

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        payload = {
            "model": self.model_id,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    f"{self.base_url}/chat/completions", json=payload, headers=headers
                )
        except httpx.HTTPError as exc:
            logger.warning("LLM provider request failed: %s", type(exc).__name__)
            raise LLMRequestError("Could not reach the configured LLM provider.") from exc

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        if response.status_code >= 400:
            logger.warning("LLM provider returned HTTP %s", response.status_code)
            raise LLMRequestError(
                f"The LLM provider returned HTTP {response.status_code}."
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMOutputError("The LLM provider returned a non-JSON response.") from exc

        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMOutputError(
                "The LLM provider response did not contain a chat message."
            ) from exc

        if not isinstance(text, str) or not text.strip():
            raise LLMOutputError("The LLM provider returned an empty message.")

        model_id = data.get("model") or self.model_id
        return LLMResponse(text=text, model_id=str(model_id), latency_ms=latency_ms)


def _build_openai_compatible(settings: Settings) -> LLMProvider:
    assert settings.llm_base_url and settings.llm_model  # validated by create_provider
    return OpenAICompatibleProvider(
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        timeout=settings.llm_timeout_seconds,
    )


register_provider("openai_compatible", _build_openai_compatible)


_CODE_FENCE = re.compile(r"^```[A-Za-z0-9_-]*\s*|\s*```$")


def _first_json_object(text: str) -> dict | None:
    cleaned = _CODE_FENCE.sub("", text.strip()).strip()
    decoder = json.JSONDecoder()
    for candidate in (cleaned, text):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, TypeError):
            pass
        for match in re.finditer(r"\{", candidate):
            try:
                parsed, _ = decoder.raw_decode(candidate[match.start():])
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
    return None


def parse_intent_output(text: str, valid_intents: Sequence[str]) -> ParsedIntent:
    """Parse and strictly validate the model's JSON answer."""
    payload = _first_json_object(text)
    if payload is None:
        raise LLMOutputError("The model response did not contain a JSON object.")

    raw_intent = payload.get("intent")
    if not isinstance(raw_intent, str) or not raw_intent.strip():
        raise LLMOutputError("The model response did not include an intent label.")

    normalized = raw_intent.strip().lower()
    known = {code.lower(): code for code in valid_intents}
    if normalized not in known:
        raise LLMOutputError(
            f"The model returned an unknown intent label: '{raw_intent.strip()[:50]}'."
        )

    explanation = payload.get("explanation") or payload.get("explanation_ar") or ""
    if not isinstance(explanation, str):
        explanation = ""

    return ParsedIntent(intent=known[normalized], explanation_ar=explanation.strip())


class LLMService:
    """High level LLM operations shared by the classification strategies."""

    def __init__(
        self,
        provider: LLMProvider,
        *,
        temperature: float = 0.0,
        max_tokens: int = 300,
        samples: int = 1,
    ) -> None:
        self.provider = provider
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.samples = max(1, samples)
        self.model_id = provider.model_id

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        return await self.provider.generate(
            messages,
            temperature=self.temperature if temperature is None else temperature,
            max_tokens=self.max_tokens if max_tokens is None else max_tokens,
        )

    async def classify(
        self, messages: Sequence[ChatMessage], valid_intents: Sequence[str]
    ) -> ClassificationResult:
        """Run the prompt ``samples`` times and aggregate the votes.

        Confidence is only reported when it is genuinely measurable: with a
        single sample there is no calibrated probability, so it is ``None``.
        With multiple samples the agreement ratio is reported as a
        ``self_consistency`` confidence.
        """
        sample_count = self.samples
        temperature = self.temperature if sample_count == 1 else max(self.temperature, 0.7)

        parsed: list[ParsedIntent] = []
        model_id = self.model_id
        for _ in range(sample_count):
            response = await self.generate(messages, temperature=temperature)
            model_id = response.model_id or model_id
            parsed.append(parse_intent_output(response.text, valid_intents))

        votes = Counter(item.intent for item in parsed)
        winner, count = sorted(votes.items(), key=lambda item: (-item[1], item[0]))[0]

        if sample_count > 1:
            confidence: float | None = round(count / sample_count, 4)
            confidence_method: str | None = "self_consistency"
        else:
            confidence = None
            confidence_method = None

        explanation = next(
            (item.explanation_ar for item in parsed if item.intent == winner and item.explanation_ar),
            "",
        )

        return ClassificationResult(
            intent=winner,
            confidence=confidence,
            confidence_method=confidence_method,
            explanation_ar=explanation,
            model_id=model_id,
            samples=sample_count,
        )
