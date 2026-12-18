import asyncio

import pytest

from app.data.few_shot_examples import FEW_SHOT_EXAMPLES
from app.data.taxonomy import DEFAULT_TAXONOMY
from app.services.few_shot import build_messages as build_few_shot_messages
from app.services.few_shot import select_examples
from app.services.llm_service import LLMOutputError, LLMService, parse_intent_output
from app.services.zero_shot import build_messages as build_zero_shot_messages
from tests.fakes import FakeProvider, json_intent

CODES = DEFAULT_TAXONOMY.codes()


def test_parse_plain_json() -> None:
    parsed = parse_intent_output(json_intent("fact", "سؤال عن معلومة."), CODES)
    assert parsed.intent == "fact"
    assert parsed.explanation_ar == "سؤال عن معلومة."


def test_parse_fenced_json() -> None:
    text = '```json\n{"intent": "math", "explanation": "حساب"}\n```'
    assert parse_intent_output(text, CODES).intent == "math"


def test_parse_json_embedded_in_prose() -> None:
    text = 'إليك التصنيف:\n{"intent": "code", "explanation": "برمجة"}\nشكرًا.'
    assert parse_intent_output(text, CODES).intent == "code"


def test_parse_is_case_insensitive() -> None:
    assert parse_intent_output('{"intent": "FACT"}', CODES).intent == "fact"


def test_parse_explanation_ar_fallback() -> None:
    parsed = parse_intent_output('{"intent": "translation", "explanation_ar": "ترجمة"}', CODES)
    assert parsed.explanation_ar == "ترجمة"


@pytest.mark.parametrize(
    "text",
    [
        "ليس JSON",
        '{"explanation": "بدون فئة"}',
        '{"intent": "unknown-intent"}',
        '{"intent": 42}',
        "",
    ],
)
def test_parse_rejects_invalid_output(text: str) -> None:
    with pytest.raises(LLMOutputError):
        parse_intent_output(text, CODES)


def test_single_sample_has_no_confidence() -> None:
    service = LLMService(FakeProvider(), samples=1)
    result = asyncio.run(
        service.classify(build_zero_shot_messages("سؤال", DEFAULT_TAXONOMY), CODES)
    )
    assert result.confidence is None
    assert result.confidence_method is None
    assert result.samples == 1


def test_self_consistency_confidence_is_agreement_ratio() -> None:
    counter = {"calls": 0}

    def alternating(prompt: str) -> str:
        counter["calls"] += 1
        return json_intent("definition" if counter["calls"] % 2 else "fact")

    service = LLMService(FakeProvider(alternating), samples=2)
    result = asyncio.run(
        service.classify(build_zero_shot_messages("سؤال", DEFAULT_TAXONOMY), CODES)
    )
    assert result.confidence == 0.5
    assert result.confidence_method == "self_consistency"
    assert result.intent == "definition"
    assert result.samples == 2


def test_zero_shot_prompt_contains_every_intent_code() -> None:
    messages = build_zero_shot_messages("ما هو النحو؟", DEFAULT_TAXONOMY)
    prompt = messages[-1].content
    for code in CODES:
        assert code in prompt
    assert "ما هو النحو؟" in prompt


def test_few_shot_prompt_contains_k_examples() -> None:
    messages = build_few_shot_messages("ما عاصمة المغرب؟", DEFAULT_TAXONOMY, k=3)
    prompt = messages[-1].content
    assert prompt.count("الإجابة:") == 3


def test_select_examples_prefers_distinct_intents() -> None:
    selected = select_examples("ما عاصمة المغرب؟", FEW_SHOT_EXAMPLES, 4)
    assert len(selected) == 4
    assert len({example.intent for example in selected}) == 4
    # similarity ranking puts the factual example first for this question
    assert selected[0].intent == "fact"
