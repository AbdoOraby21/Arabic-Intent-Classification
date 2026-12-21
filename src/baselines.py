# -*- coding: utf-8 -*-
"""
baselines.py
All zero-shot / few-shot baselines of PROJECT 6 in one place (v1 originals + v2 improvements).
Used by evaluate.py, and runnable on its own for a quick score check:   python baselines.py

Put this file next to nlp_utils.py, intent_classifier.py, the dataset and the two JSON files
(few_shot_examples_v3.json / intent_mapping_provisional.json - the "_1" copies are found too).

Systems
-------
zero_shot_v1          particle rules of the original project (first word -> intent)
zero_shot_v2          improved hand-written rules, no training and no examples
legacy_rag_predict    v1 Few-Shot RAG: TF-IDF kNN voting + particle prior
CuratedFewShotKNN     TRUE few-shot: only the curated examples of few_shot_examples_v3.json
                      (115 questions) are the support set
FewShotKNN            v2 kNN voting over the whole leak-free reference set, in a richer feature
                      space (word + char n-grams + structural cues)
"""
import json
import os
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity

from nlp_utils import load_dataset, make_splits, normalize_arabic, tokenize, softmax
from intent_classifier import ArabicIntentClassifier, DATASET_PATH, ZERO_SHOT_MAP

HERE = os.path.dirname(os.path.abspath(__file__))
K_SHOTS = 5


# ---------------------------------------------------------------- JSON assets
def find_asset(*names):
    """First existing file among `names` (next to this script, then the working dir)."""
    for base in (HERE, os.getcwd()):
        for n in names:
            p = os.path.join(base, n)
            if os.path.exists(p):
                return p
    raise FileNotFoundError("none of %s found next to the script" % (names,))


def load_assets():
    with open(find_asset("few_shot_examples_v3.json", "few_shot_examples_v3_1.json"), encoding="utf-8") as f:
        examples = json.load(f)
    with open(find_asset("intent_mapping_provisional.json", "intent_mapping_provisional_1.json"), encoding="utf-8") as f:
        mapping = {int(k): v for k, v in json.load(f).items()}        # id -> English name
    ar_to_id = {e["intent_ar"]: e["intent"] for e in examples}         # Arabic label -> id
    return examples, mapping, ar_to_id


def describe(intent_ar, mapping, ar_to_id):
    """Arabic label -> {'intent_ar', 'intent_id', 'intent_en'} using the JSON mapping."""
    i = ar_to_id.get(intent_ar)
    return {"intent_ar": intent_ar, "intent_id": i, "intent_en": mapping.get(i)}


# ---------------------------------------------------------------- zero-shot v1 (original rules)
def zero_shot_v1(raw: str) -> str:
    toks = tokenize(raw)
    return ZERO_SHOT_MAP.get(toks[0] if toks else "", "معلوماتي")


def zero_shot_predict(test_df):
    """v1 zero-shot over a DataFrame (uses the normalized text column)."""
    return [zero_shot_v1(t) for t in test_df["clean_text"]]


# ---------------------------------------------------------------- zero-shot v2 (improved rules)
BIGRAMS = {
    "كيف يمكن": "اقتراح", "بم يمكن": "اقتراح", "فيم تكمن": "اقتراح",
    "ما الفرق": "مقارنة", "فيم يختلف": "مقارنة", "فيم تختلف": "مقارنة",
    "ماذا يعني": "تعريف", "ماذا تعني": "تعريف",
    "ماذا تحب": "رأي", "ماذا تفضل": "رأي", "ما رايك": "رأي", "ماذا تظن": "رأي", "ماذا لو": "رأي",
    "ماذا يحدث": "شرح",
    "اعرب عن": "رأي",            # "express your opinion", not grammatical parsing
}
UNIGRAMS = {
    "لماذا": "تفسير", "لم": "تفسير", "علل": "تفسير",
    "علام": "شرح", "كيف": "شرح", "اشرح": "شرح", "وضح": "شرح",
    "احسب": "حساب", "اعرب": "إعراب", "رتب": "ترتيب",
    "قارن": "مقارنة", "ميز": "مقارنة", "عرف": "تعريف",
    "اقترح": "اقتراح", "استنتج": "استدلال",
    "هل": "اختيار", "اي": "اختيار", "ايهما": "اختيار",
    "الام": "تخطيط",
    "اذكر": "معلوماتي", "عدد": "معلوماتي", "من": "معلوماتي", "متى": "معلوماتي", "اين": "معلوماتي", "كم": "معلوماتي",
}


def zero_shot_v2(raw: str) -> str:
    toks = normalize_arabic(raw).split()
    if not toks:
        return "معلوماتي"
    two = " ".join(toks[:2])
    if two in BIGRAMS:
        return BIGRAMS[two]
    if toks[0] in UNIGRAMS:
        return UNIGRAMS[toks[0]]
    r = str(raw).strip()
    if re.match(r"^أ[يتنل]", r) and r.endswith(("؟", "?")):      # fused yes/no particle: أتصعد.. أيتكون.. أليس..
        return "اختيار"
    if not re.search(r"[؟?]", r) and toks[0].startswith("ال"):   # declarative sentence
        return "شرح"
    return "معلوماتي"


def validate_rules(ar_to_id):
    """Every rule must point to an intent that exists in the JSON mapping."""
    targets = set(BIGRAMS.values()) | set(UNIGRAMS.values()) | {"معلوماتي", "اختيار", "شرح"}
    return sorted(t for t in targets if t not in ar_to_id)


# ---------------------------------------------------------------- few-shot v1 (legacy RAG)
def legacy_rag_predict(ref_df, test_df, k=K_SHOTS):
    """v1 Few-Shot RAG: TF-IDF kNN weighted voting + particle prior (logic unchanged from v1)."""
    intents = sorted(ref_df["Intent"].unique().tolist())
    vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True)
    X_ref = vec.fit_transform(ref_df["clean_text"])
    sims = cosine_similarity(vec.transform(test_df["clean_text"]), X_ref)

    particle_prior = {}
    norm_p = ref_df["QuestionParticle"].apply(normalize_arabic)
    for p, g in ref_df.groupby(norm_p):
        if len(g) >= 5:
            vc = g["Intent"].value_counts()
            particle_prior[p] = (vc.index[0], vc.iloc[0] / len(g))

    preds = []
    for i in range(len(test_df)):
        toks = tokenize(test_df["clean_text"].iloc[i])
        fw = toks[0] if toks else ""
        top = np.argsort(sims[i])[::-1][:k]
        scores = {c: 0.0 for c in intents}
        for rank, j in enumerate(top):
            scores[ref_df["Intent"].iloc[j]] += sims[i, j] * (1.0 / (rank + 1)) ** 0.35
        if fw in particle_prior:
            scores[particle_prior[fw][0]] += 0.12 * particle_prior[fw][1]
        probs = softmax([scores[c] * 6.0 for c in intents])
        preds.append(intents[int(np.argmax(probs))])
    return preds


# ---------------------------------------------------------------- few-shot v2 (kNN)
def feature_extractor(ref_df):
    """Vectorizers fitted on reference TEXT (labels are not used by the kNN classes below)."""
    return ArabicIntentClassifier(df=ref_df.copy(), build_retrieval=False)


class FewShotKNN:
    """kNN voting over a labelled reference set."""

    def __init__(self, k=15, sim_power=3.0, rank_decay=0.35, prior_alpha=0.5):
        self.k, self.pw, self.decay, self.alpha = k, sim_power, rank_decay, prior_alpha

    def fit(self, ref_df, fe=None):
        self.fe = fe or feature_extractor(ref_df)
        self.intents = self.fe.intents
        ix = {c: i for i, c in enumerate(self.intents)}
        self.y = np.array([ix[c] for c in ref_df["Intent"]])
        self.prior = np.bincount(self.y, minlength=len(self.intents)) / len(self.y)
        self.X = self.fe._features(ref_df["QuestionText"].tolist())
        return self

    def predict(self, texts):
        S = cosine_similarity(self.fe._features(list(texts)), self.X)
        out = []
        for i in range(S.shape[0]):
            v = np.zeros(len(self.intents))
            for r, j in enumerate(np.argsort(S[i])[::-1][: self.k]):
                v[self.y[j]] += (S[i, j] ** self.pw) * (1.0 / (r + 1)) ** self.decay
            out.append(self.intents[int((v / self.prior ** self.alpha).argmax())])
        return out


class CuratedFewShotKNN(FewShotKNN):
    """
    True few-shot: the support set is ONLY the curated examples of few_shot_examples_v3.json.
    The class balance is built into that file, so no prior correction is used.
    (k=7, power 1 were picked on reference rows that are not curated examples - never on the test set.)
    """

    def __init__(self, k=7, sim_power=1.0, rank_decay=0.35):
        super().__init__(k=k, sim_power=sim_power, rank_decay=rank_decay, prior_alpha=0.0)

    def fit(self, ref_df, examples, fe=None):
        self.fe = fe or feature_extractor(ref_df)
        self.intents = self.fe.intents
        ix = {c: i for i, c in enumerate(self.intents)}
        self.y = np.array([ix[e["intent_ar"]] for e in examples])
        self.prior = np.ones(len(self.intents))
        self.X = self.fe._features([e["question"] for e in examples])
        return self


# ---------------------------------------------------------------- quick check
if __name__ == "__main__":
    df = load_dataset(DATASET_PATH)
    ref_orig, ref, test = make_splits(df)
    y = test["Intent"].tolist()
    examples, mapping, ar_to_id = load_assets()
    test_ids, test_texts = set(test["QuestionID"]), set(test["clean_text"])
    examples = [e for e in examples                      # safety: never use a test question as an example
                if e["sample_id"] not in test_ids and normalize_arabic(e["question"]) not in test_texts]
    print("rule targets missing from the JSON mapping:", validate_rules(ar_to_id) or "none")
    print("-" * 86)

    def show(name, pred):
        print(f"{name:<44} accuracy {accuracy_score(y, pred) * 100:5.2f}%   macro-F1 {f1_score(y, pred, average='macro'):.4f}")

    fe = feature_extractor(ref)
    show("zero-shot v1 (particle rules)", zero_shot_predict(test))
    show("zero-shot v2 (improved rules)", [zero_shot_v2(t) for t in test["QuestionText"]])
    show("few-shot, curated examples only (%d)" % len(examples), CuratedFewShotKNN().fit(ref, examples, fe).predict(test["QuestionText"]))
    show("few-shot RAG v1 (leak-free reference)", legacy_rag_predict(ref, test))
    show("few-shot kNN v2, full reference (%d)" % len(ref), FewShotKNN().fit(ref, fe).predict(test["QuestionText"]))
    print("-" * 86)
    print("example:", describe(zero_shot_v2("كيف يمكن تقليل استهلاك الطاقة؟"), mapping, ar_to_id))
