
import json
import re
import torch

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM


# =========================
# Project Paths
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"

MAPPING_PATH = (
    DATASET_DIR / "mappings" / "intent_mapping_provisional.json"
)

FEW_SHOT_PATH = (
    DATASET_DIR / "examples" / "few_shot_examples.json"
)

MODEL_ID = "Qwen/Qwen3-0.6B"


class QwenArabicEngine:

    def __init__(self):

        # Device configuration
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        # Load intent mapping
        with open(MAPPING_PATH, "r", encoding="utf-8-sig") as f:
            self.mapping = json.load(f)

        # Load few-shot examples
        with open(FEW_SHOT_PATH, "r", encoding="utf-8-sig") as f:
            self.examples = json.load(f)

        # Prepare labels
        self.labels_text = "\n".join(
            f"{key}: {value}"
            for key, value in self.mapping.items()
        )

        # Load model
        print(f"Loading {MODEL_ID}...")
        print(f"Device: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=self.dtype,
            device_map="auto",
            use_kernels=False
        )

        self.model.eval()

        print("Qwen engine loaded successfully.")

    # =========================
    # Prompt Building
    # =========================

    def build_prompt(self, question, method="zero_shot"):

        if method not in ("zero_shot", "few_shot"):
            raise ValueError(
                "method must be zero_shot or few_shot"
            )

        prompt = f"""
أنت نظام متخصص في تصنيف الأسئلة باللغة العربية حسب الغرض الأساسي من السؤال (Intent Classification).

مهمتك:
اقرأ السؤال جيدًا، وافهم ما الذي يريده السائل تحديدًا، ثم اختر فئة واحدة فقط من الفئات المتاحة.

الفئات المتاحة:
{self.labels_text}

تعريف الفئات:

0 - Parse:
الأسئلة التي تطلب الإعراب أو التحليل النحوي للكلمات والجمل.

1 - Selection:
الأسئلة التي تطلب اختيار إجابة أو تحديد صحة شيء أو المفاضلة بين اختيارات محددة.

2 - Inference:
الأسئلة التي تطلب استنتاج نتيجة أو استخلاص معنى من معلومات أو أدلة معطاة.

3 - Suggestion:
الأسئلة التي تطلب اقتراحًا أو نصيحة أو حلًا أو طريقة مناسبة للتعامل مع مشكلة.

4 - Planning:
الأسئلة التي تتعلق بالتخطيط أو تحديد الأهداف أو الخطوات المستقبلية.

5 - Ordering:
الأسئلة التي تطلب ترتيب عناصر أو أرقام أو أحداث وفق تسلسل معين.

6 - Definition:
الأسئلة التي تطلب تعريف مفهوم أو توضيح ماهيته أو تحديد المقصود بمصطلح أو شيء معين.

7 - Explanatory:
الأسئلة التي تطلب تعليل سبب حدوث موقف أو فعل أو ظاهرة، خاصة عندما يكون المطلوب تبرير السبب.

8 - Prediction:
الأسئلة التي تطلب توقع ما قد يحدث في المستقبل أو التنبؤ بنتيجة محتملة.

9 - Calculation:
الأسئلة التي تتطلب إجراء عملية حسابية أو إيجاد قيمة رقمية باستخدام الحساب.

10 - Opinion:
الأسئلة التي تطلب رأيًا شخصيًا أو تفضيلًا أو وجهة نظر أو اختيارًا يعبر عن موقف شخصي.

11 - Explain:
الأسئلة التي تطلب شرح كيفية حدوث ظاهرة أو آلية عمل شيء أو تأثير عامل على شيء آخر.

12 - Informational:
الأسئلة التي تطلب معلومة أو حقيقة أو وصفًا أو تفسيرًا عامًا، ولا تنتمي بوضوح إلى فئة أكثر تخصصًا.

13 - Comparison:
الأسئلة التي تطلب المقارنة بين شيئين أو أكثر من حيث أوجه التشابه أو الاختلاف أو الخصائص.

قواعد مهمة للتمييز بين الفئات:

- استنتج نتيجة من معلومات أو أدلة: Inference (2).
- اطلب اقتراحًا أو نصيحة أو حلًا: Suggestion (3).
- اطلب تعليل سبب موقف أو فعل: Explanatory (7).
- اطلب شرح آلية أو كيفية حدوث ظاهرة أو تأثيرها: Explain (11).
- اطلب حقيقة أو معلومة عامة: Informational (12).
- اطلب تعريف مفهوم أو تحديد ماهيته: Definition (6).
- اطلب رأيًا أو تفضيلًا شخصيًا: Opinion (10).
- اطلب توقع حدث مستقبلي: Prediction (8).
- اطلب ترتيب عناصر: Ordering (5).
- اطلب حساب قيمة رقمية: Calculation (9).
- اطلب مقارنة أو توضيح اختلاف وتشابه: Comparison (13).
- اطلب اختيارًا أو تحديد صحة شيء: Selection (1).
- اطلب خطة أو هدفًا مستقبليًا: Planning (4).
- اطلب إعرابًا أو تحليلًا نحويًا: Parse (0).

لا تعتمد على كلمة واحدة فقط لتحديد Intent.
افهم المعنى الكامل للسؤال والغرض الأساسي منه.

إذا بدأ السؤال بكلمة "كيف"، فلا تصنفه تلقائيًا Explain.
حدد هل المطلوب رأي شخصي أو اقتراح أو شرح آلية أو معلومة عامة.

إذا بدأ السؤال بكلمة "ما"، فلا تصنفه تلقائيًا Informational.
افحص هل المطلوب تعريف أو مقارنة أو استنتاج أو معلومة.

لا تخلط بين:
- Explanatory: لماذا حدث الشيء؟
- Explain: كيف تحدث الظاهرة أو تعمل الآلية؟
- Inference: ما النتيجة التي يمكن استنتاجها؟
- Suggestion: ما الحل أو الاقتراح المناسب؟
- Opinion: ما رأي الشخص أو تفضيله؟

خطوات اتخاذ القرار:

1. حدد المطلوب الأساسي من السؤال.
2. قارن المطلوب بتعريفات الفئات.
3. اختر الفئة الأكثر تطابقًا مع الغرض الأساسي.
4. لا تختَر أكثر من Intent واحد.
5. إذا لم ينطبق تخصص واضح، اختر Informational (12).

قواعد الإخراج:

- أخرج JSON صالحًا فقط.
- قيمة intent يجب أن تكون رقمًا صحيحًا من 0 إلى 13.
- لا تكتب اسم الفئة داخل قيمة intent.
- لا تضف أي نص خارج JSON.
- اكتب تفسيرًا قصيرًا باللغة العربية يوضح سبب اختيار الفئة.

"""

        # Add few-shot examples
        if method == "few_shot":

            prompt += """
أمثلة تدريبية مصنفة:

استخدم الأمثلة التالية لفهم طريقة التصنيف، لكن لا تعتمد على التشابه اللفظي وحده.
افهم الغرض من كل سؤال قبل اختيار الفئة.

"""

            for example in self.examples:

                prompt += (
                    f'السؤال: {example["question"]}\n'
                    f'Intent: {example["intent"]}\n\n'
                )

        # Add target question
        prompt += f"""
السؤال المطلوب تصنيفه:

{question}

أعد النتيجة بصيغة JSON فقط:

{{"intent": 0, "explanation": "تفسير قصير بالعربية"}}
"""

        return prompt

    # =========================
    # Text Generation
    # =========================

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens=100):

        messages = [
            {
                "role": "system",
                "content": (
                    "You are an Arabic question intent classification "
                    "assistant. Follow the requested JSON format exactly. "
                    "Return only valid JSON."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        formatted_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt"
        ).to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id
        )

        generated_tokens = outputs[0][
            inputs["input_ids"].shape[-1]:
        ]

        return self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

    # =========================
    # Output Parsing
    # =========================

    def parse_result(self, raw):

        match = re.search(
            r"\{.*?\}",
            raw,
            re.DOTALL
        )

        if not match:

            return {
                "intent": None,
                "explanation": "لم يتمكن النظام من استخراج JSON صحيح.",
                "raw_output": raw
            }

        try:

            result = json.loads(match.group())

            intent = result.get("intent")

            # Reject non-integer intent values
            if isinstance(intent, bool) or not isinstance(intent, int):
                raise ValueError("Intent must be an integer")

            if str(intent) not in self.mapping:
                raise ValueError("Unknown intent")

            return {
                "intent": intent,
                "intent_name": self.mapping[str(intent)],
                "explanation": str(
                    result.get("explanation", "")
                ),
                "raw_output": raw
            }

        except (
            ValueError,
            TypeError,
            json.JSONDecodeError
        ):

            return {
                "intent": None,
                "explanation": "خرج الموديل بتصنيف غير صالح.",
                "raw_output": raw
            }

    # =========================
    # Prediction
    # =========================

    def predict(self, question, method="zero_shot"):

        if method not in ("zero_shot", "few_shot"):
            raise ValueError(
                "method must be zero_shot or few_shot"
            )

        prompt = self.build_prompt(
            question,
            method
        )

        raw = self.generate(prompt)

        return self.parse_result(raw)


# =========================
# Main
# =========================

if __name__ == "__main__":

    engine = QwenArabicEngine()

    question = "ما أسباب التغير المناخي؟"

    for method in ("zero_shot", "few_shot"):

        print(f"\n--- {method.upper()} ---")

        result = engine.predict(
            question,
            method
        )

        print(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2
            )
        )
