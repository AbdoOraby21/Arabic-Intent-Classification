"""Intent taxonomy for Arabic question intent classification."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Intent:
    code: str
    label_ar: str
    label_en: str
    description_ar: str


@dataclass(frozen=True, slots=True)
class IntentTaxonomy:
    intents: tuple[Intent, ...]

    def codes(self) -> tuple[str, ...]:
        return tuple(intent.code for intent in self.intents)

    def get(self, code: str) -> Intent | None:
        for intent in self.intents:
            if intent.code == code:
                return intent
        return None

    def label_ar(self, code: str) -> str:
        intent = self.get(code)
        return intent.label_ar if intent else code

    def prompt_block(self) -> str:
        return "\n".join(
            f"- {intent.code}: {intent.label_ar} ({intent.label_en}) — {intent.description_ar}"
            for intent in self.intents
        )


DEFAULT_TAXONOMY = IntentTaxonomy(
    intents=(
        Intent(
            code="definition",
            label_ar="تعريف",
            label_en="Definition",
            description_ar="سؤال يطلب تعريف مفهوم أو مصطلح أو معنى كلمة.",
        ),
        Intent(
            code="explanation",
            label_ar="شرح",
            label_en="Explanation",
            description_ar="سؤال يطلب شرح فكرة أو توضيح آلية عمل شيء ما.",
        ),
        Intent(
            code="comparison",
            label_ar="مقارنة",
            label_en="Comparison",
            description_ar="سؤال يطلب المقارنة بين شيئين أو أكثر أو بيان الفروق بينها.",
        ),
        Intent(
            code="cause",
            label_ar="سبب",
            label_en="Cause",
            description_ar="سؤال عن سبب حدوث ظاهرة أو حدث معين (لماذا حدث ذلك؟).",
        ),
        Intent(
            code="procedure",
            label_ar="إجراء",
            label_en="Procedure",
            description_ar="سؤال عن كيفية تنفيذ شيء ما أو خطوات إنجازه.",
        ),
        Intent(
            code="example",
            label_ar="مثال",
            label_en="Example",
            description_ar="سؤال يطلب مثالًا أو نموذجًا توضيحيًا.",
        ),
        Intent(
            code="fact",
            label_ar="حقيقة",
            label_en="Factual lookup",
            description_ar="سؤال يطلب معلومة واقعية محددة مثل رقم أو تاريخ أو اسم شخص أو مكان.",
        ),
        Intent(
            code="opinion",
            label_ar="رأي",
            label_en="Opinion",
            description_ar="سؤال يطلب رأيًا أو تقييمًا شخصيًا.",
        ),
        Intent(
            code="math",
            label_ar="رياضيات",
            label_en="Mathematics",
            description_ar="سؤال حسابي أو رياضي يطلب حل مسألة أو معادلة.",
        ),
        Intent(
            code="code",
            label_ar="برمجة",
            label_en="Programming",
            description_ar="سؤال عن البرمجة أو كتابة الشيفرة أو تصحيح الأخطاء البرمجية.",
        ),
        Intent(
            code="translation",
            label_ar="ترجمة",
            label_en="Translation",
            description_ar="سؤال يطلب ترجمة نص من لغة إلى أخرى.",
        ),
        Intent(
            code="other",
            label_ar="أخرى",
            label_en="Other",
            description_ar="أي سؤال لا ينتمي إلى الفئات السابقة.",
        ),
    )
)
