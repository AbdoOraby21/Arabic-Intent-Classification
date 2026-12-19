
import json
import re

from src.llm_engine import LLMEngine
from src.llm_prompt import IntentPromptBuilder


class ZeroShotClassifier:

    def __init__(self):
        self.engine = LLMEngine()
        self.prompt_builder = IntentPromptBuilder()
        self.intents = self.prompt_builder.intents

    def parse_response(self, response: str) -> dict:

        match = re.search(r"\{[\s\S]*?\}", response)

        if not match:
            raise ValueError(
                f"No JSON object found in model response:\n{response}"
            )

        result = json.loads(match.group())

        required_keys = {
            "intent_id",
            "intent",
            "explanation",
        }

        if not required_keys.issubset(result):
            raise ValueError("Model response is missing required fields.")

        intent_id = result["intent_id"]

        if isinstance(intent_id, bool) or not isinstance(intent_id, int):
            raise ValueError("intent_id must be an integer.")

        if intent_id not in self.intents:
            raise ValueError(f"Invalid intent_id: {intent_id}")

        expected_intent = self.intents[intent_id]

        if result["intent"] != expected_intent:
            raise ValueError(
                f"Intent mismatch: expected '{expected_intent}', "
                f"received '{result['intent']}'"
            )

        if not isinstance(result["explanation"], str):
            raise ValueError("Explanation must be a string.")

        return {
            "intent_id": intent_id,
            "intent": expected_intent,
            "explanation": result["explanation"].strip(),
        }

    def classify_question(self, question: str) -> dict:

        prompt = self.prompt_builder.build_zero_shot_prompt(question)

        response = self.engine.generate(
            prompt,
            max_new_tokens=128,
        )

        result = self.parse_response(response)

        return {
            "question": question,
            **result,
        }


if __name__ == "__main__":

    classifier = ZeroShotClassifier()

    test_questions = [
        "ما المقصود بالذكاء الاصطناعي؟",
        "ما الفرق بين التعلم الآلي والتعلم العميق؟",
        "كم يساوي حاصل جمع 25 و 35؟",
        "ما رأيك في استخدام الذكاء الاصطناعي في التعليم؟",
        "أعرب كلمة العلم في جملة العلم نور.",
    ]

    print("\n" + "=" * 60)
    print("ZERO-SHOT INTENT CLASSIFICATION")
    print("=" * 60)

    for question in test_questions:

        print(f"\nQuestion: {question}")

        try:
            result = classifier.classify_question(question)

            print("Intent ID:", result["intent_id"])
            print("Intent:", result["intent"])
            print("Explanation:", result["explanation"])

        except Exception as error:
            print("Classification Error:", error)

        print("-" * 60)
