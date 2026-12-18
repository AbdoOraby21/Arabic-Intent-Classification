"""Zero-shot prompting strategy."""

from collections.abc import Sequence

from app.data.taxonomy import IntentTaxonomy
from app.services.llm_service import (
    ChatMessage,
    ClassificationResult,
    LLMService,
)

SYSTEM_PROMPT = (
    "أنت مصنّف نوايا للأسئلة العربية الفصحى. مهمتك اختيار فئة نية واحدة فقط من القائمة المعطاة. "
    "لا تختلق فئات جديدة، وأجب دائمًا بكائن JSON صالح دون أي نص إضافي."
)


def build_messages(question: str, taxonomy: IntentTaxonomy) -> list[ChatMessage]:
    user_prompt = (
        "صنّف السؤال العربي التالي إلى واحدة من فئات النية المحددة.\n\n"
        f"فئات النية المتاحة:\n{taxonomy.prompt_block()}\n\n"
        f"السؤال: {question}\n\n"
        "أعد الإجابة على شكل كائن JSON فقط بالصيغة التالية:\n"
        '{"intent": "<رمز_الفئة>", "explanation": "<شرح عربي قصير لا يتجاوز سطرين>"}'
    )
    return [
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(role="user", content=user_prompt),
    ]


class ZeroShotClassifier:
    method = "zero_shot"

    def __init__(self, llm: LLMService, taxonomy: IntentTaxonomy) -> None:
        self.llm = llm
        self.taxonomy = taxonomy

    async def classify(self, question: str) -> ClassificationResult:
        messages: Sequence[ChatMessage] = build_messages(question, self.taxonomy)
        return await self.llm.classify(messages, self.taxonomy.codes())
