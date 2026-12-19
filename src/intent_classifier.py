"""Zero-shot / retrieval-few-shot intent classifier (no fine-tuning).

* labels come ONLY from dataset/mappings/intent_mapping.json (Arabic names)
* the model answers with the label name; we rank all 14 names by log-prob
* few-shot examples are the k nearest TRAIN questions (TF-IDF), not a fixed set
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.text_utils import normalize

ROOT = Path(__file__).resolve().parent.parent
MAPPING_FILE = ROOT / "dataset" / "mappings" / "intent_mapping.json"

# Short convention guide taken from how AAFAQ questions are actually labelled
# (the label follows the opening word / verb far more than the topic).
GUIDE = """دليل التصنيف (حسب صيغة السؤال):
- لماذا / لم / علّل → تفسير
- علام يعتمد / اشرح / كيف تعمل → شرح
- اقترح / كيف يمكن تحسين أو تعزيز أو علاج → اقتراح
- ماذا تعني / عرّف / ما المقصود → تعريف
- ما رأيك / أعرب عن رأيك / ماذا تفضل / ماذا تحب → رأي
- قارن / ميّز بين / ما الفرق / فيم تختلف → مقارنة
- رتّب → ترتيب
- احسب → حساب
- أعرب الجملة → إعراب
- استنتج → استدلال
- إلام تهدف أو تسعى (هدف شخصي أو مؤسسي) → تخطيط
- إلام يمكن أن يؤدي / ماذا سيحدث مستقبلًا → تنبؤ
- سؤال إجابته نعم أو لا (هل / أ…) → اختيار
- كم / متى / من / أين / ما هو (حقيقة) → معلوماتي"""


def load_labels(mapping_file: Path = MAPPING_FILE) -> List[str]:
    with open(mapping_file, encoding="utf-8") as f:
        m = json.load(f)
    labels = [name for name, _ in sorted(m["intent_to_id"].items(), key=lambda x: x[1])]
    assert len(labels) == m["num_classes"] == len(set(labels)) == 14
    return labels


def _form_text(question: str, repeat: int = 4) -> str:
    """Question text + its opening-word patterns (repeated to up-weight them).

    Intent follows the question FORM (opening words), not the topic, so plain
    character n-grams retrieve topical neighbours with the wrong label
    (kNN accuracy 0.73). Up-weighting the first 1-3 words gives 0.90.
    """
    w = normalize(question).split()
    pat = [f"P1_{w[0]}", f"P2_{'_'.join(w[:2])}", f"P3_{'_'.join(w[:3])}"] if w else []
    return " ".join(pat * repeat) + " " + " ".join(w)


class ExampleRetriever:
    """k-nearest training questions by form-aware word TF-IDF cosine."""

    def __init__(self, train_df: pd.DataFrame):
        self.df = train_df.reset_index(drop=True)
        self.vec = TfidfVectorizer(analyzer="word", token_pattern=r"\S+",
                                   ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform(self.df["QuestionText"].map(_form_text))

    def top_k(self, question: str, k: int) -> List[Dict[str, str]]:
        sims = (self.matrix @ self.vec.transform([_form_text(question)]).T).toarray().ravel()
        idx = np.argsort(-sims)[:k][::-1]          # most similar example last
        return [{"question": self.df.at[i, "QuestionText"],
                 "intent": self.df.at[i, "Intent"]} for i in idx]


def build_messages(question: str, labels: Sequence[str],
                   examples: Optional[Sequence[Dict[str, str]]] = None) -> List[Dict[str, str]]:
    system = ("أنت مصنّف لنوايا الأسئلة العربية. اقرأ السؤال وأجب باسم التصنيف فقط.\n"
              "التصنيفات: " + "، ".join(labels) + "\n\n" + GUIDE)
    parts = []
    for ex in examples or []:
        parts.append(f"السؤال: {ex['question']}\nالتصنيف: {ex['intent']}")
    parts.append(f"السؤال: {question}\nالتصنيف:")
    return [{"role": "system", "content": system},
            {"role": "user", "content": "\n\n".join(parts)}]


class RankClassifier:
    def __init__(self, engine, labels: Sequence[str],
                 retriever: Optional[ExampleRetriever] = None, k: int = 8,
                 length_normalize: bool = False):
        self.engine, self.labels = engine, list(labels)
        self.retriever, self.k = retriever, k
        self.length_normalize = length_normalize

    def scores(self, question: str) -> Dict[str, float]:
        examples = self.retriever.top_k(question, self.k) if self.retriever else None
        messages = build_messages(question, self.labels, examples)
        return self.engine.score_labels(messages, self.labels, self.length_normalize)

    def predict(self, question: str) -> str:
        s = self.scores(question)
        return max(s, key=s.get)
