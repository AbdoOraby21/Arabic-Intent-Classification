
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.llm_config import (
    MODEL_NAME,
    DEVICE,
    TORCH_DTYPE,
    MAX_NEW_TOKENS,
)


class LLMEngine:

    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.loaded = False

    def load_model(self):

        if self.loaded:
            return

        print(f"Loading model: {MODEL_NAME}")
        print(f"Device: {DEVICE}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            use_fast=False,
            trust_remote_code=True,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
          MODEL_NAME,
          dtype=TORCH_DTYPE,
          device_map="auto" if DEVICE == "cuda" else None,
          trust_remote_code=False,
          low_cpu_mem_usage=True,
          use_kernels=False,
     )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.eval()
        self.loaded = True

        print("Qwen model loaded successfully.")

        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / (1024 ** 3)
            print(f"GPU memory allocated: {allocated:.2f} GB")

    def generate(self, prompt, max_new_tokens=MAX_NEW_TOKENS):

        if not self.loaded:
            self.load_model()

        messages = [
            {
                "role": "user",
                "content": prompt,
            }
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True,
        )

        input_device = self.model.get_input_embeddings().weight.device
        inputs = inputs.to(input_device)

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]

        response = self.tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        ).strip()

        return response

    def score_labels(self, messages, labels, length_normalize=False):
        """Log-prob of each label string as the assistant answer (rank classification)."""
        from src.scoring import score_candidates, pick

        if not self.loaded:
            self.load_model()

        prompt_ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if hasattr(prompt_ids, "input_ids"):
            prompt_ids = prompt_ids["input_ids"]
        candidates = [
            self.tokenizer(label, add_special_tokens=False)["input_ids"]
            for label in labels
        ]
        scores = score_candidates(
            self.model, prompt_ids, candidates, length_normalize
        )
        return pick(labels, scores)


if __name__ == "__main__":

    engine = LLMEngine()
    engine.load_model()

    test_prompt = """
أنت مساعد ذكي يفهم اللغة العربية.

أجب عن السؤال التالي بإجابة عربية قصيرة وواضحة:

ما المقصود بالذكاء الاصطناعي؟
"""

    print("\n" + "=" * 55)
    print("QWEN GENERATION TEST")
    print("=" * 55)

    answer = engine.generate(
        test_prompt,
        max_new_tokens=100,
    )

    print("\nQuestion: ما المقصود بالذكاء الاصطناعي؟")
    print("\nModel Answer:")
    print(answer)
