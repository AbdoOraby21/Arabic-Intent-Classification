"""Few-shot prompting strategy with similarity-based example selection."""

from collections.abc import Sequence

from app.data.few_shot_examples import FEW_SHOT_EXAMPLES, FewShotExample
from app.data.taxonomy import IntentTaxonomy
from app.services.llm_service import (
    ChatMessage,
    ClassificationResult,
    LLMService,
)
from app.services.zero_shot import SYSTEM_PROMPT
from app.utils.text import jaccard_similarity, tokenize


def select_examples(
    question: str,
    examples: Sequence[FewShotExample] = FEW_SHOT_EXAMPLES,
    k: int = 4,
) -> list[FewShotExample]:
    """Pick up to ``k`` examples, preferring lexical similarity and diversity."""
    if k <= 0:
        return []

    question_tokens = tokenize(question)
    ranked = sorted(
        examples,
        key=lambda ex: (
            -jaccard_similarity(question_tokens, tokenize(ex.question)),
            ex.intent,
            ex.question,
        ),
    )

    selected: list[FewShotExample] = []
    seen_intents: set[str] = set()
    for example in ranked:
        if example.intent in seen_intents:
            continue
        selected.append(example)
        seen_intents.add(example.intent)
        if len(selected) == k:
            return selected

    for example in ranked:
        if example in selected:
            continue
        selected.append(example)
        if len(selected) == k:
            break
    return selected


def build_messages(
    question: str,
    taxonomy: IntentTaxonomy,
    examples: Sequence[FewShotExample] = FEW_SHOT_EXAMPLES,
    k: int = 4,
) -> list[ChatMessage]:
    selected = select_examples(question, examples, k)
    examples_block = "\n\n".join(
        f"سؤال: {example.question}\n"
        f'الإجابة: {{"intent": "{example.intent}", "explanation": "{example.explanation_ar}"}}'
        for example in selected
    )

    user_prompt = (
        "صنّف السؤال العربي التالي إلى واحدة من فئات النية المحددة.\n\n"
        f"فئات النية المتاحة:\n{taxonomy.prompt_block()}\n\n"
        f"أمثلة توضيحية:\n{examples_block}\n\n"
        f"السؤال: {question}\n\n"
        "أعد الإجابة على شكل كائن JSON فقط بالصيغة التالية:\n"
        '{"intent": "<رمز_الفئة>", "explanation": "<شرح عربي قصير لا يتجاوز سطرين>"}'
    )
    return [
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(role="user", content=user_prompt),
    ]


class FewShotClassifier:
    method = "few_shot"

    def __init__(
        self,
        llm: LLMService,
        taxonomy: IntentTaxonomy,
        *,
        k: int = 4,
        examples: Sequence[FewShotExample] = FEW_SHOT_EXAMPLES,
    ) -> None:
        self.llm = llm
        self.taxonomy = taxonomy
        self.k = k
        self.examples = examples

    async def classify(self, question: str) -> ClassificationResult:
        messages = build_messages(question, self.taxonomy, self.examples, self.k)
        return await self.llm.classify(messages, self.taxonomy.codes())
