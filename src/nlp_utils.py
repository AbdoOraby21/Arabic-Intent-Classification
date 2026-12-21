# -*- coding: utf-8 -*-
"""
nlp_utils.py
Shared Arabic NLP utilities built directly from AIN4101 Practical Sheets 1, 2, 3, 5, and 7.
"""
import re
import math
from collections import Counter


def remove_diacritics(text: str) -> str:
    """Remove Arabic diacritics (tashkeel: tanwin, fatha, damma, kasra, sukun, shadda)."""
    # From Practical Sheet 3, Example 1.1
    return re.sub(r"[\u064B-\u0652\u0670]", "", str(text))


def normalize_arabic(text: str) -> str:
    """
    Normalize Arabic text:
    - Remove diacritics (Sheet 3)
    - Unify alef forms (أ، إ، آ -> ا) (Sheet 3 & Sheet 7)
    - Remove punctuation and extra spaces (Sheet 1 & Sheet 7)
    """
    text = remove_diacritics(text)
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    # Remove punctuation while keeping Arabic/Latin letters and digits
    text = re.sub(r"[؟?.,،!؛;:\"'()\[\]{}«»-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_label(label: str) -> str:
    """Normalize Arabic label for evaluation (Sheet 7, Example 7.1)."""
    text = str(label)
    for old, new in [("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ة", "ه"), ("ى", "ي")]:
        text = text.replace(old, new)
    return text.replace(".", "").strip()


def tokenize(text: str) -> list:
    """Tokenize normalized Arabic text into words (Sheet 1 & Sheet 3)."""
    clean = normalize_arabic(text)
    return clean.split()


def softmax(scores: list) -> list:
    """
    Numerically stable softmax over a list of scores.
    From Practical Sheet 4 (Example 8.1) & Sheet 5 (Example 2.2).
    """
    if not scores:
        return []
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def cosine_counter(text_a: str, text_b: str) -> float:
    """
    Compute cosine similarity between two Arabic texts using word-count vectors (Counter).
    From Practical Sheet 7, Example 5.1 (RAG: Retrieve and Augment).
    """
    va = Counter(tokenize(text_a))
    vb = Counter(tokenize(text_b))
    if not va or not vb:
        return 0.0
    dot = sum(va[w] * vb[w] for w in va)
    na = math.sqrt(sum(x * x for x in va.values()))
    nb = math.sqrt(sum(x * x for x in vb.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


# Arabic intent explanations (grounded in the AAFAQ dataset labels)
INTENT_EXPLANATIONS = {
    "معلوماتي": "يسأل هذا السؤال عن معلومة أو حقيقة محددة (مثل اسم، مكان، زمان، أو وصف عام).",
    "تفسير": "يطلب هذا السؤال توضيح السبب أو العلة وراء حدوث شيء ما (غالباً يبدأ بـ لماذا أو علل).",
    "شرح": "يطلب هذا السؤال شرح كيفية حدوث أمر أو توضيح تفاصيله وآليته (غالباً يبدأ بـ كيف أو اشرح).",
    "رأي": "يستفسر هذا السؤال عن وجهة نظر شخصية أو تفضيل أو تقييم ذاتي.",
    "اقتراح": "يطلب هذا السؤال تقديم مقترحات أو حلول أو أفكار أو توصيات.",
    "مقارنة": "يطلب هذا السؤال المقارنة بين شيئين أو أكثر وبيان أوجه الشبه والاختلاف.",
    "اختيار": "يطرح هذا السؤال خيارات محددة أو سؤال نعم/لا لاختيار الإجابة الأنسب.",
    "حساب": "يتطلب هذا السؤال إجراء عملية حسابية أو رياضية للوصول إلى نتيجة رقمية.",
    "تعريف": "يطلب هذا السؤال تعريف مفهوم أو مصطلح محدد وبيان معناه.",
    "تخطيط": "يتعلق هذا السؤال بوضع خطط أو أهداف مستقبلية أو خطوات عمل.",
    "إعراب": "يطلب هذا السؤال التحليل النحوي وإعراب كلمة أو جملة في اللغة العربية.",
    "ترتيب": "يطلب هذا السؤال ترتيب مجموعة من العناصر أو الأرقام أو الأحداث وفق معيار محدد.",
    "استدلال": "يطلب هذا السؤال استنتاج معلومات أو مخاطر أو نتائج غير مذكورة مباشرة.",
    "تنبؤ": "يتعلق هذا السؤال بتوقع ما قد يحدث في المستقبل بناءً على معطيات حالية.",
}


def build_few_shot_prompt(query: str, shots: list, intents: list, anchors: list = None) -> str:
    """
    Build a structured Few-Shot prompt for an LLM.
    From Practical Sheet 6 (Example 8.1) & Sheet 7 (Example 3.1).

    anchors (optional): curated examples from few_shot_examples_v3.json
    (dicts with 'question' and 'intent_ar'), shown first so the LLM sees
    every intent at least once before the retrieved (query-specific) shots.
    """
    intents_str = "، ".join(intents)
    prompt = (
        "أنت نظام ذكي لتصنيف نية الأسئلة العربية (Arabic Question Intent Classification).\n"
        f"صنّف السؤال التالي إلى واحدة فقط من النوايا التالية: [{intents_str}]\n"
        "أعد النتيجة بصيغة:\n"
        "النية: <اسم النية>\n"
        "الشرح: <تفسير مختصر باللغة العربية>\n\n"
    )
    if anchors:
        prompt += "أمثلة مرجعية ثابتة لكل نية:\n"
        for a in anchors:
            prompt += f"- {a['question']}  ←  {a['intent_ar']}\n"
        prompt += "\n"
    prompt += "أمثلة توضيحية (Few-Shot Examples):\n"
    for i, shot in enumerate(shots, start=1):
        prompt += f"مثال {i}:\n"
        prompt += f"السؤال: {shot['QuestionText']}\n"
        prompt += f"النية: {shot['Intent']}\n\n"

    prompt += f"السؤال الجديد:\nالسؤال: {query}\nالنية:"
    return prompt


# ---------------------------------------------------------------------------
# v2 additions: richer (still fully offline, no pretrained model) text views
# ---------------------------------------------------------------------------
_DIAC_RE = re.compile(r"[\u064B-\u0652\u0670]")
_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ف", "ب", "ل", "ك")
_SUFFIXES = ("ات", "ون", "ين", "ان", "ها", "هم", "كم", "نا", "ية", "ه", "ة", "ي")


def normalize_aggressive(text: str) -> str:
    """normalize_arabic + unify ة/ه, ى/ي, drop tatweel and hamza-on-waw/ya."""
    t = normalize_arabic(text)
    t = t.replace("ـ", "")
    t = t.replace("ة", "ه").replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    return t


def light_stem(word: str) -> str:
    """Tiny rule-based light stemmer (prefix/suffix stripping). No external resources."""
    w = word
    for p in _PREFIXES:
        if w.startswith(p) and len(w) - len(p) >= 3:
            w = w[len(p):]
            break
    for s in _SUFFIXES:
        if w.endswith(s) and len(w) - len(s) >= 3:
            w = w[: -len(s)]
            break
    return w


def structure_tokens(raw: str) -> str:
    """
    Cheap structural cues that signal the intent / sub-source of a question:
    first 1-3 words, punctuation style, diacritics, digits, quotes, length bucket.
    """
    raw = str(raw)
    toks = normalize_aggressive(raw).split()
    out = []
    for n in (1, 2, 3):
        if len(toks) >= n:
            out.append("F%d_%s" % (n, "_".join(toks[:n])))
    if toks:
        out.append("L1_" + toks[-1])
    s = raw.strip()
    out.append("END_Q" if s.endswith(("؟", "?")) else ("END_DOT" if s.endswith(".") else "END_OTHER"))
    out.append("DIAC" if _DIAC_RE.search(raw) else "NODIAC")
    if re.search(r"\d", raw):
        out.append("HASDIGIT")
    if re.search(r"[\"«»“”]", raw):
        out.append("HASQUOTE")
    if ":" in raw:
        out.append("HASCOLON")
    n = len(toks)
    out.append("LEN_%s" % ("1-3" if n <= 3 else "4-5" if n <= 5 else "6-8" if n <= 8 else "9-12" if n <= 12 else "13+"))
    return " ".join(out)


def stem_text(raw: str) -> str:
    return " ".join(light_stem(w) for w in normalize_aggressive(raw).split())


def char_text(raw: str) -> str:
    return normalize_aggressive(raw)


# ---------------------------------------------------------------------------
# v2: data loading, leak-free splitting, JSON asset helpers
# ---------------------------------------------------------------------------
import json
import os
import pandas as pd
from sklearn.model_selection import train_test_split


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path).dropna(subset=["QuestionText", "Intent"]).reset_index(drop=True)
    df["clean_text"] = df["QuestionText"].apply(normalize_arabic)
    return df


def make_splits(df: pd.DataFrame, test_size: int = 1500, seed: int = 42):
    """
    Same stratified split as v1 (so numbers are comparable), plus a leak-free
    reference set.

    Returns (ref_original, ref_leak_free, test):
      ref_original  - the v1 reference set (contains questions whose normalized
                      text also appears in the test set -> optimistic scores)
      ref_leak_free - ref_original minus every row whose normalized text appears
                      in the test set
      test          - 1,500 held-out questions
    """
    ref, test = train_test_split(df, test_size=test_size, random_state=seed, stratify=df["Intent"])
    ref = ref.reset_index(drop=True)
    test = test.reset_index(drop=True)
    ref_clean = ref[~ref["clean_text"].isin(set(test["clean_text"]))].reset_index(drop=True)
    return ref, ref_clean, test


def label_conflict_texts(df: pd.DataFrame) -> set:
    """Normalized texts that appear in the dataset with more than one Intent label."""
    g = df.groupby("clean_text")["Intent"].nunique()
    return set(g[g > 1].index)


def load_intent_mapping(path: str) -> dict:
    """intent_mapping_provisional.json -> {int id: English name}"""
    with open(path, encoding="utf-8") as f:
        return {int(k): v for k, v in json.load(f).items()}


def load_few_shot(path: str) -> list:
    """few_shot_examples_v3.json -> list of example dicts"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)
