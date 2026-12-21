# -*- coding: utf-8 -*-
"""
intent_classifier.py  (v2)
PROJECT 6: Arabic Question Intent Classification

Fully offline, NO pretrained model. Built from:
- Arabic normalization + light rule-based stemming            (Sheets 1, 3, 7)
- TF-IDF word n-grams + character n-grams + structural cues   (Sheet 2)
- Multinomial Logistic Regression with balanced class weights (Sheets 4, 5)
- RAG-style retrieval (TF-IDF cosine) kept for explanations and for the
  Few-Shot prompt builder                                      (Sheets 2, 6, 7)
- Curated intent metadata from the two JSON assets:
    intent_mapping_provisional.json   (intent id -> English name)
    few_shot_examples_v3.json         (curated anchor examples per intent)

What changed vs v1 (kNN voting): the decision is now made by a linear model
trained on richer features, instead of voting among the 5 nearest questions.
Retrieval is still used to show the closest reference questions.
"""
import os
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

from nlp_utils import (
    normalize_arabic,
    stem_text,
    char_text,
    structure_tokens,
    tokenize,
    INTENT_EXPLANATIONS,
    build_few_shot_prompt,
    load_dataset,
    load_intent_mapping,
    load_few_shot,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(HERE, "AAFAQ_Dataset_utf_formatted.csv")
MAPPING_PATH = os.path.join(HERE, "intent_mapping_provisional.json")
FEW_SHOT_PATH = os.path.join(HERE, "few_shot_examples_v3.json")
MODEL_PATH = os.path.join(HERE, "intent_model.pt")
LEGACY_MODEL_PATH = os.path.join(HERE, "intent_model.joblib")   # older name, still loadable

ZERO_SHOT_MAP = {
    "لماذا": "تفسير", "لم": "تفسير", "علل": "تفسير",
    "كيف": "شرح", "اشرح": "شرح", "وضح": "شرح",
    "احسب": "حساب",
    "اعرب": "إعراب",
    "رتب": "ترتيب",
    "قارن": "مقارنة", "فيم": "مقارنة",
    "عرف": "تعريف",
    "اقترح": "اقتراح",
    "استنتج": "استدلال",
    "هل": "اختيار", "اي": "اختيار", "ايهما": "اختيار",
}


class ArabicIntentClassifier:
    def __init__(
        self,
        dataset_path: str = DATASET_PATH,
        k_shots: int = 5,
        df: pd.DataFrame = None,
        C: float = 30.0,
        mapping_path: str = MAPPING_PATH,
        few_shot_path: str = FEW_SHOT_PATH,
        build_retrieval: bool = True,
    ):
        """
        df: optional training DataFrame (columns QuestionText, Intent, ...).
            evaluate.py passes the leak-free reference set here; the terminal
            app trains on the whole dataset.
        """
        self.k_shots = k_shots
        self.C = C

        if df is None:
            df = load_dataset(dataset_path)
        else:
            df = df.dropna(subset=["QuestionText", "Intent"]).reset_index(drop=True)
            if "clean_text" not in df.columns:
                df["clean_text"] = df["QuestionText"].apply(normalize_arabic)
        self.df = df

        # ---- intent metadata (ids follow sorted Arabic labels, same as the JSON mapping)
        self.intents = sorted(self.df["Intent"].unique().tolist())
        mapping = load_intent_mapping(mapping_path) if os.path.exists(mapping_path) else {}
        self.intent_id = {ar: i for i, ar in enumerate(self.intents)}
        self.intent_en = {ar: mapping.get(i, "") for i, ar in enumerate(self.intents)}

        # ---- curated anchors for the prompt: up to 2 per intent
        self.anchors = []
        if os.path.exists(few_shot_path):
            per_intent = {}
            for ex in load_few_shot(few_shot_path):
                per_intent.setdefault(ex["intent_ar"], []).append(ex)
            for ar in self.intents:
                self.anchors.extend(per_intent.get(ar, [])[:2])

        self._fit_classifier()
        if build_retrieval:
            self._fit_retrieval()

    # ------------------------------------------------------------------ training
    def _make_vectorizers(self):
        return [
            TfidfVectorizer(analyzer="word", tokenizer=str.split, token_pattern=None,
                            ngram_range=(1, 2), sublinear_tf=True, preprocessor=stem_text),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True,
                            preprocessor=char_text, min_df=2),
            TfidfVectorizer(analyzer="word", tokenizer=str.split, token_pattern=None,
                            lowercase=False, sublinear_tf=True, preprocessor=structure_tokens),
        ]

    def _features(self, texts, fit: bool = False):
        mats = []
        for v in self.vectorizers:
            mats.append(v.fit_transform(texts) if fit else v.transform(texts))
        return sp.hstack(mats).tocsr()

    def _fit_classifier(self):
        self.vectorizers = self._make_vectorizers()
        X = self._features(self.df["QuestionText"].tolist(), fit=True)
        self.model = LogisticRegression(C=self.C, class_weight="balanced", max_iter=500)
        self.model.fit(X, self.df["Intent"].values)
        assert list(self.model.classes_) == self.intents

    def _fit_retrieval(self):
        """TF-IDF index over the training questions, used for the 'closest examples' display."""
        self.ret_vectorizer = TfidfVectorizer(
            tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True
        )
        self.ret_matrix = self.ret_vectorizer.fit_transform(self.df["clean_text"])

    # ------------------------------------------------------------------ save / load
    def save(self, path: str = MODEL_PATH):
        """
        Persist the trained classifier (vectorizers + model + retrieval index) to ONE file.
        The default name ends in .pt. The content is a standard Python pickle written with joblib
        (the model is scikit-learn, not PyTorch): load it back with ArabicIntentClassifier.load().
        """
        joblib.dump(self, path, compress=3)
        return path

    @staticmethod
    def load(path: str = MODEL_PATH) -> "ArabicIntentClassifier":
        """Load a classifier saved with save(). Needs nlp_utils.py importable and the same scikit-learn version."""
        if not os.path.exists(path) and path == MODEL_PATH and os.path.exists(LEGACY_MODEL_PATH):
            path = LEGACY_MODEL_PATH
        return joblib.load(path)

    # ------------------------------------------------------------------ inference
    def predict_proba_batch(self, texts) -> np.ndarray:
        """Return an (n, n_intents) probability matrix; columns follow self.intents."""
        return self.model.predict_proba(self._features(list(texts)))

    def predict_batch(self, texts):
        P = self.predict_proba_batch(texts)
        labels = [self.intents[i] for i in P.argmax(1)]
        return labels, P

    def retrieve_few_shot_examples(self, query: str, top_k: int = None) -> list:
        if top_k is None:
            top_k = self.k_shots
        q_vec = self.ret_vectorizer.transform([normalize_arabic(query)])
        sims = cosine_similarity(q_vec, self.ret_matrix)[0]
        shots = []
        for idx in np.argsort(sims)[::-1][:top_k]:
            row = self.df.iloc[idx]
            shots.append({
                "QuestionID": int(row["QuestionID"]),
                "QuestionText": row["QuestionText"],
                "Intent": row["Intent"],
                "QuestionParticle": row.get("QuestionParticle", ""),
                "AnswerType": row.get("AnswerType", ""),
                "Similarity": float(sims[idx]),
            })
        return shots

    def predict(self, query: str, top_k: int = None, mode: str = "few-shot") -> dict:
        """
        mode:
          - "zero-shot": particle/rule baseline (no training data used)
          - "few-shot" : trained linear model (+ retrieved reference questions for display)
        """
        if top_k is None:
            top_k = self.k_shots

        clean_q = normalize_arabic(query)
        tokens = tokenize(query)
        first_word = tokens[0] if tokens else ""

        shots = self.retrieve_few_shot_examples(query, top_k=top_k)
        prompt = build_few_shot_prompt(query, shots, self.intents, anchors=self.anchors)

        if mode == "zero-shot":
            pred_intent = ZERO_SHOT_MAP.get(first_word, "معلوماتي")
            confidence = 0.70 if first_word in ZERO_SHOT_MAP else 0.45
            top_3 = [(pred_intent, confidence)]
        else:
            probs = self.predict_proba_batch([query])[0]
            order = np.argsort(probs)[::-1]
            top_3 = [(self.intents[i], float(probs[i])) for i in order[:3]]
            pred_intent, confidence = top_3[0]

        explanation = INTENT_EXPLANATIONS.get(
            pred_intent,
            "تم تصنيف السؤال بناءً على تشابهه الدلالي واللغوي مع أسئلة قاعدة بيانات AAFAQ.",
        )
        reasoning = (
            f"{explanation} "
            f"(أقرب مثال مرجعي: \"{shots[0]['QuestionText']}\" بنسبة تشابه {shots[0]['Similarity']:.2f} "
            f"وبنية: {shots[0]['Intent']})"
        )

        return {
            "query": query,
            "normalized": clean_q,
            "tokens": tokens,
            "predicted_intent": pred_intent,
            "predicted_intent_id": self.intent_id.get(pred_intent),
            "predicted_intent_en": self.intent_en.get(pred_intent, ""),
            "confidence": confidence,
            "top_3_intents": top_3,
            "explanation": reasoning,
            "retrieved_shots": shots,
            "few_shot_prompt": prompt,
        }


def train_and_save(dataset_path: str = DATASET_PATH, model_path: str = MODEL_PATH) -> "ArabicIntentClassifier":
    """Train on the WHOLE dataset and save the model to model_path (default: intent_model.pt)."""
    clf = ArabicIntentClassifier(dataset_path, k_shots=5)
    clf.save(model_path)
    return clf


def run_terminal_app():
    print("=" * 70)
    print("   نظام تصنيف نية الأسئلة العربية - Arabic Question Intent Classifier (v2)")
    print("   Course: AIN4101 | Dataset: AAFAQ (5,009 Arabic Questions)")
    print("=" * 70)
    if os.path.exists(MODEL_PATH) or os.path.exists(LEGACY_MODEL_PATH):
        print("جاري تحميل النموذج المحفوظ...")
        clf = ArabicIntentClassifier.load(MODEL_PATH)
    else:
        print("جاري تحميل البيانات وتدريب النموذج...")
        clf = train_and_save(DATASET_PATH, MODEL_PATH)
        print(f"تم حفظ النموذج في الملف: {os.path.basename(MODEL_PATH)}")
    print(f"تم التحميل بنجاح! عدد الأسئلة: {len(clf.df)} | عدد النوايا: {len(clf.intents)}")
    print("النوايا المتاحة:", "، ".join(clf.intents))
    print("-" * 70)
    print("اكتب سؤالك باللغة العربية واضغط Enter.")
    print("أوامر إضافية: اكتب 'prompt' لعرض الـ Few-Shot Prompt | اكتب 'exit' للخروج.")
    print("-" * 70)

    last_result = None
    while True:
        try:
            user_input = input("\nسؤالك > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nتم إنهاء البرنامج.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "خروج", "q"}:
            print("شكراً لاستخدامك النظام!")
            break
        if user_input.lower() == "prompt":
            if last_result:
                print("\n" + "=" * 50)
                print("Few-Shot Prompt المُنشأ للسؤال السابق:")
                print("=" * 50)
                print(last_result["few_shot_prompt"])
            else:
                print("لا يوجد سؤال سابق لعرض الـ Prompt الخاص به.")
            continue

        result = clf.predict(user_input, top_k=5, mode="few-shot")
        last_result = result

        print("\n" + "-" * 55)
        print(f"  السؤال بعد التطبيع (Normalized): {result['normalized']}")
        print(f"  النية المتوقعة (Predicted Intent): {result['predicted_intent']}  [{result['predicted_intent_en']}]")
        print(f"  درجة الثقة (Confidence):          {result['confidence'] * 100:.1f}%")
        print(f"  الشرح (Explanation):              {result['explanation']}")
        print("  أعلى 3 احتمالات (Top-3):")
        for intent, prob in result["top_3_intents"]:
            print(f"    - {intent}: {prob * 100:.1f}%")
        print("  أقرب 3 أمثلة مرجعية من داتا AAFAQ (RAG):")
        for i, shot in enumerate(result["retrieved_shots"][:3], start=1):
            print(f"    {i}. [{shot['Intent']}] (تشابه: {shot['Similarity']:.2f}) {shot['QuestionText']}")
        print("-" * 55)


if __name__ == "__main__":
    run_terminal_app()
