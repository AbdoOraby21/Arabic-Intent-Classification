"""Curated few-shot examples for Arabic question intent classification.

Each example pairs a Modern Standard Arabic question with its intent code and
a short Arabic explanation. Examples are selected at request time by lexical
similarity to the incoming question (see ``app.services.few_shot``).
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FewShotExample:
    question: str
    intent: str
    explanation_ar: str


FEW_SHOT_EXAMPLES: tuple[FewShotExample, ...] = (
    FewShotExample(
        question="ما هو الذكاء الاصطناعي؟",
        intent="definition",
        explanation_ar="السؤال يطلب تعريف مفهوم الذكاء الاصطناعي.",
    ),
    FewShotExample(
        question="ما معنى كلمة «الفونيم» في علم الأصوات؟",
        intent="definition",
        explanation_ar="السؤال يطلب معنى مصطلح لغوي.",
    ),
    FewShotExample(
        question="كيف يعمل المحرك الكهربائي؟",
        intent="explanation",
        explanation_ar="السؤال يطلب شرح آلية عمل المحرك.",
    ),
    FewShotExample(
        question="اشرح لي كيف يتم تحليل النصوص العربية باستخدام نماذج المحولات.",
        intent="explanation",
        explanation_ar="السؤال يطلب شرح طريقة تحليل النصوص.",
    ),
    FewShotExample(
        question="ما الفرق بين التعلم العميق والتعلم الآلي؟",
        intent="comparison",
        explanation_ar="السؤال يقارن بين مفهومين.",
    ),
    FewShotExample(
        question="قارن بين قاعدة البيانات العلائقية وغير العلائقية.",
        intent="comparison",
        explanation_ar="السؤال يطلب مقارنة بين نوعين من قواعد البيانات.",
    ),
    FewShotExample(
        question="لماذا يظهر قوس قزح في السماء بعد المطر؟",
        intent="cause",
        explanation_ar="السؤال يسأل عن سبب ظهور قوس قزح.",
    ),
    FewShotExample(
        question="ما سبب ارتفاع درجة الحرارة في الصيف؟",
        intent="cause",
        explanation_ar="السؤال يسأل عن سبب ظاهرة طبيعية.",
    ),
    FewShotExample(
        question="كيف أنشئ حسابًا على منصة جوجل كولاب؟",
        intent="procedure",
        explanation_ar="السؤال يطلب خطوات إنشاء حساب.",
    ),
    FewShotExample(
        question="ما خطوات تثبيت بايثون على ويندوز؟",
        intent="procedure",
        explanation_ar="السؤال يطلب خطوات تنفيذ مهمة.",
    ),
    FewShotExample(
        question="أعطني مثالًا على جملة اسمية في اللغة العربية.",
        intent="example",
        explanation_ar="السؤال يطلب مثالًا توضيحيًا.",
    ),
    FewShotExample(
        question="مثال على استخدام دالة map في بايثون.",
        intent="example",
        explanation_ar="السؤال يطلب مثالًا برمجيًا.",
    ),
    FewShotExample(
        question="ما عاصمة المملكة المغربية؟",
        intent="fact",
        explanation_ar="السؤال يطلب معلومة واقعية محددة.",
    ),
    FewShotExample(
        question="كم عدد حروف اللغة العربية؟",
        intent="fact",
        explanation_ar="السؤال يطلب رقمًا واقعيًا محددًا.",
    ),
    FewShotExample(
        question="برأيك، هل تعلم البرمجة مفيد للأطفال؟",
        intent="opinion",
        explanation_ar="السؤال يطلب رأيًا شخصيًا.",
    ),
    FewShotExample(
        question="ما رأيك في استخدام الذكاء الاصطناعي في التعليم؟",
        intent="opinion",
        explanation_ar="السؤال يطلب تقييمًا شخصيًا.",
    ),
    FewShotExample(
        question="احسب ناتج 12 مضروبًا في 8.",
        intent="math",
        explanation_ar="السؤال يطلب عملية حسابية.",
    ),
    FewShotExample(
        question="حل المعادلة 2س + 5 = 15.",
        intent="math",
        explanation_ar="السؤال يطلب حل معادلة رياضية.",
    ),
    FewShotExample(
        question="اكتب دالة بايثون تتحقق من كون العدد أوليًا.",
        intent="code",
        explanation_ar="السؤال يطلب كتابة شيفرة برمجية.",
    ),
    FewShotExample(
        question="كيف أصلح خطأ IndexError في بايثون؟",
        intent="code",
        explanation_ar="السؤال عن تصحيح خطأ برمجي.",
    ),
    FewShotExample(
        question="ترجم الجملة التالية إلى الإنجليزية: «العلم نور».",
        intent="translation",
        explanation_ar="السؤال يطلب ترجمة نص.",
    ),
    FewShotExample(
        question="كيف نقول «قاعدة بيانات» بالإنجليزية؟",
        intent="translation",
        explanation_ar="السؤال يطلب ترجمة مصطلح.",
    ),
    FewShotExample(
        question="أهلًا، كيف حالك اليوم؟",
        intent="other",
        explanation_ar="عبارة تحية لا تنتمي إلى فئات النية الأخرى.",
    ),
    FewShotExample(
        question="اكتب لي رسالة بريد إلكتروني رسمية لطلب إجازة.",
        intent="other",
        explanation_ar="طلب إنشاء نص عام لا يطابق فئات النية المحددة.",
    ),
)
