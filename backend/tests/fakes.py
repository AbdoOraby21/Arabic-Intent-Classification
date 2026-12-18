"""Deterministic test doubles for the LLM provider (never used in production)."""

import json
from collections.abc import Callable, Sequence

from app.services.llm_service import ChatMessage, LLMResponse, LLMService

Responder = Callable[[str], "str | Exception"]


def json_intent(intent: str, explanation: str = "شرح تجريبي قصير.") -> str:
    return json.dumps({"intent": intent, "explanation": explanation}, ensure_ascii=False)


class FakeProvider:
    name = "fake"

    def __init__(
        self, responder: Responder | None = None, *, model_id: str = "fake-intent-model"
    ) -> None:
        self.responder: Responder = responder or (lambda prompt: json_intent("other"))
        self.model_id = model_id
        self.calls: list[str] = []

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        prompt = "\n".join(message.content for message in messages)
        self.calls.append(prompt)
        result = self.responder(prompt)
        if isinstance(result, Exception):
            raise result
        return LLMResponse(text=result, model_id=self.model_id, latency_ms=1.0)


def intent_responder(mapping: dict[str, str], default: str = "other") -> Responder:
    def responder(prompt: str) -> str:
        for needle, intent in mapping.items():
            if needle in prompt:
                return json_intent(intent)
        return json_intent(default)

    return responder


def make_llm(responder: Responder | None = None, *, samples: int = 1) -> LLMService:
    return LLMService(
        FakeProvider(responder), temperature=0.0, max_tokens=300, samples=samples
    )
