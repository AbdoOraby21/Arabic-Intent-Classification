# -*- coding: utf-8 -*-
"""
evaluate.py  (v3 - single evaluation file)
Evaluation for PROJECT 6: Arabic Question Intent Classification.
Scores EVERY system (v1 baselines, v2 baselines, full v2 model) on the same 1,500 test questions.

Protocol (fixes the data leakage found in v1)
---------------------------------------------
* Same stratified split as v1: 1,500 held-out test questions, rest = reference/training set.
* v1 let identical questions (same normalized text) sit in both the reference set and the test set.
  Here every reference question whose normalized text appears in the test set is removed
  ("leak-free reference set"), so the test set is genuinely unseen text.
* Grouped 5-fold cross-validation on the reference set is reported for the full v2 model.
* The JSON assets are verified (curated examples match the dataset labels, are not in the test set,
  and use the same English names as the mapping file).

Run next to nlp_utils.py, intent_classifier.py, baselines.py, the dataset and the two JSON files:
    python evaluate.py
Writes: evaluation_summary.txt, evaluation_results.csv, evaluation_report.md
Also saves the final model (trained on the WHOLE dataset) to intent_model.pt.
"""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from nlp_utils import load_dataset, make_splits, label_conflict_texts, normalize_label, normalize_arabic
from intent_classifier import ArabicIntentClassifier, DATASET_PATH, MODEL_PATH, train_and_save
from baselines import (
    load_assets, validate_rules, zero_shot_predict, zero_shot_v2, legacy_rag_predict,
    FewShotKNN, CuratedFewShotKNN, feature_extractor,
)


def grouped_cv(ref_df, n_splits=5, seed=0):
    sgk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y = ref_df["Intent"].values
    pred = np.empty(len(y), dtype=object)
    for tr, va in sgk.split(ref_df, y, groups=ref_df["clean_text"]):
        m = ArabicIntentClassifier(df=ref_df.iloc[tr].copy(), build_retrieval=False)
        pred[va], _ = m.predict_batch(ref_df["QuestionText"].iloc[va])
    return accuracy_score(y, pred), f1_score(y, pred, average="macro")


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def run_evaluation():
    t0 = time.time()
    df = load_dataset(DATASET_PATH)
    ref_orig, ref, test = make_splits(df)
    y = test["Intent"].tolist()
    texts = test["QuestionText"]
    n = len(y)
    conflicts = label_conflict_texts(df)
    n_dup_test = int(test["clean_text"].isin(set(ref_orig["clean_text"])).sum())
    n_removed = len(ref_orig) - len(ref)

    # ---------------- JSON asset checks
    examples, mapping, ar_to_id = load_assets()
    by_id = df.set_index("QuestionID")
    test_ids, test_texts = set(test["QuestionID"]), set(test["clean_text"])
    bad_label = [e["sample_id"] for e in examples
                 if e["sample_id"] not in by_id.index or by_id.loc[e["sample_id"], "Intent"] != e["intent_ar"]]
    leaked = [e["sample_id"] for e in examples
              if e["sample_id"] in test_ids or normalize_arabic(e["question"]) in test_texts]
    bad_map = [e["sample_id"] for e in examples if mapping.get(e["intent"]) != e["intent_en"]]
    missing_targets = validate_rules(ar_to_id)
    usable = [e for e in examples if e["sample_id"] not in set(leaked)]   # never use a test question as an example

    # ---------------- all systems on the same test set
    fe = feature_extractor(ref)
    clf = ArabicIntentClassifier(df=ref.copy(), build_retrieval=False)
    logreg_pred, P = clf.predict_batch(texts)
    intents = clf.intents
    top3 = np.argsort(P, axis=1)[:, ::-1][:, :3]
    top3_ok = [y[i] in [intents[j] for j in top3[i]] for i in range(n)]

    preds = {
        "zero_shot_v1": zero_shot_predict(test),
        "zero_shot_v2": [zero_shot_v2(t) for t in texts],
        "few_shot_curated": CuratedFewShotKNN().fit(ref, usable, fe).predict(texts),
        "rag_v1_original_split": legacy_rag_predict(ref_orig, test),
        "rag_v1_leak_free": legacy_rag_predict(ref, test),
        "knn_v2": FewShotKNN().fit(ref, fe).predict(texts),
        "logreg_v2": logreg_pred,
    }
    names = {
        "zero_shot_v1": "Zero-shot v1 (particle rules)",
        "zero_shot_v2": "Zero-shot v2 (improved rules)",
        "few_shot_curated": "Few-shot, curated JSON examples only (%d)" % len(usable),
        "rag_v1_original_split": "Few-shot RAG v1 - original split (has leakage)",
        "rag_v1_leak_free": "Few-shot RAG v1 - leak-free reference",
        "knn_v2": "Few-shot kNN v2 (richer features, K=15)",
        "logreg_v2": "Full model v2 (TF-IDF word+char+structure + LogReg)",
    }

    # ---------------- metrics
    metrics = {}
    for k, p in preds.items():
        a = accuracy_score(y, p)
        metrics[k] = dict(acc=a, macro=f1_score(y, p, average="macro"), wtd=f1_score(y, p, average="weighted"),
                          ci=1.96 * np.sqrt(a * (1 - a) / n) * 100)
    norm_acc = accuracy_score([normalize_label(t) for t in y], [normalize_label(p) for p in logreg_pred])
    top3_acc = float(np.mean(top3_ok))
    cv_acc, cv_f1 = grouped_cv(ref)
    zs2_ref_acc = accuracy_score(ref["Intent"], [zero_shot_v2(t) for t in ref["QuestionText"]])
    reports = {k: classification_report(y, preds[k], zero_division=0, output_dict=True)
               for k in ("logreg_v2", "zero_shot_v2", "few_shot_curated", "knn_v2")}
    reports_txt = {k: classification_report(y, preds[k], zero_division=0)
                   for k in ("logreg_v2", "zero_shot_v2", "few_shot_curated", "knn_v2")}
    elapsed = time.time() - t0

    # ---------------- text summary
    L = [
        "=" * 96,
        "   PROJECT 6: Arabic Question Intent Classification - Full Evaluation",
        "=" * 96,
        f"Dataset size:                         {len(df)} questions, {len(intents)} intents",
        f"Test set:                             {n} questions (stratified, seed 42 - same as v1)",
        f"Reference set (original / leak-free): {len(ref_orig)} / {len(ref)} questions",
        f"Leakage found in v1:                  {n_dup_test} test questions had an identical text in the reference set;",
        f"                                      {n_removed} reference rows removed",
        f"Identical texts with conflicting labels: {len(conflicts)} groups (see dataset_label_conflicts.csv)",
        "-" * 96,
        f"{'System':<56}{'Accuracy':>10}{'Macro-F1':>10}{'Weighted-F1':>13}{'95% CI':>9}",
    ]
    for k, label in names.items():
        m = metrics[k]
        L.append(f"{label:<56}{m['acc'] * 100:>9.2f}%{m['macro']:>10.4f}{m['wtd']:>13.4f}{'+/-%.2f' % m['ci']:>9}")
    L += [
        "-" * 96,
        "Full model v2 - additional metrics:",
        f"  Normalized accuracy:                {norm_acc * 100:.2f}%",
        f"  Top-3 accuracy:                     {top3_acc * 100:.2f}%",
        f"  Grouped 5-fold CV on reference:     accuracy {cv_acc * 100:.2f}%  macro-F1 {cv_f1:.4f}",
        f"Zero-shot v2 rules on the reference set: {zs2_ref_acc * 100:.2f}% accuracy",
        "-" * 96,
        "JSON asset checks:",
        f"  curated examples: {len(examples)} | label mismatches vs dataset: {len(bad_label)} | "
        f"inside test set: {len(leaked)} | English-name mismatches vs mapping: {len(bad_map)}",
        f"  zero-shot v2 rule targets missing from mapping: {missing_targets or 'none'}",
        "-" * 96,
    ]
    for k in reports_txt:
        L += [f"Per-intent report - {names[k]}", reports_txt[k]]
    L += [
        "Notes:",
        " - 'تنبؤ' has 8 questions in the whole dataset (2 in the test set) and 'استدلال' 26 (8 in test),",
        "   so their F1 - and macro-F1 - swing a lot with a single question.",
        " - Zero-shot v2 rules were written after looking at question-opening statistics of the dataset,",
        "   so its score is slightly optimistic (reference-set accuracy above vs test accuracy).",
        f"Elapsed Time: {elapsed:.2f} seconds",
        "=" * 96,
    ]
    text = "\n".join(L)
    print(text)
    with open("evaluation_summary.txt", "w", encoding="utf-8") as f:
        f.write(text)

    # ---------------- results CSV (all systems side by side)
    out = pd.DataFrame({"QuestionID": test["QuestionID"], "QuestionText": texts, "TrueIntent": y})
    for k in names:
        out[k] = preds[k]
    out["logreg_v2_confidence"] = np.round(P.max(1), 4)
    out["logreg_v2_top3_correct"] = top3_ok
    for k in names:
        out[k + "_correct"] = [t == p for t, p in zip(y, preds[k])]
    out.to_csv("evaluation_results.csv", index=False, encoding="utf-8-sig")

    # ---------------- markdown report (numbers only)
    R = ["# Evaluation Report - Arabic Question Intent Classification", ""]
    R += ["## 1. Setup", "", md_table(["Item", "Value"], [
        ["Dataset size", f"{len(df)} questions, {len(intents)} intents"],
        ["Test set", f"{n} questions (stratified, seed 42)"],
        ["Reference set, original split", f"{len(ref_orig)} questions"],
        ["Reference set, leak-free", f"{len(ref)} questions"],
        ["Test questions with an identical text in the original reference set", n_dup_test],
        ["Reference rows removed to make it leak-free", n_removed],
        ["Identical texts with conflicting labels", f"{len(conflicts)} groups"],
        ["Evaluation time", f"{elapsed:.2f} seconds"],
    ]), ""]
    R += ["## 2. Results on the test set - all systems", "", md_table(
        ["System", "Accuracy", "Macro-F1", "Weighted-F1", "95% CI"],
        [[names[k], f"{m['acc'] * 100:.2f}%", f"{m['macro']:.4f}", f"{m['wtd']:.4f}", f"+/-{m['ci']:.2f}"]
         for k, m in metrics.items()]), ""]
    R += ["## 3. Full model v2 - additional metrics", "", md_table(["Metric", "Value"], [
        ["Accuracy", f"{metrics['logreg_v2']['acc'] * 100:.2f}%"],
        ["Normalized accuracy", f"{norm_acc * 100:.2f}%"],
        ["Top-3 accuracy", f"{top3_acc * 100:.2f}%"],
        ["Macro-F1", f"{metrics['logreg_v2']['macro']:.4f}"],
        ["Weighted-F1", f"{metrics['logreg_v2']['wtd']:.4f}"],
        ["95% CI for accuracy", f"+/-{metrics['logreg_v2']['ci']:.2f} points"],
        ["Grouped 5-fold CV on reference - accuracy", f"{cv_acc * 100:.2f}%"],
        ["Grouped 5-fold CV on reference - macro-F1", f"{cv_f1:.4f}"],
        ["Zero-shot v2 rules on the reference set - accuracy", f"{zs2_ref_acc * 100:.2f}%"],
    ]), ""]
    R += ["## 4. JSON asset checks", "", md_table(["Check", "Result"], [
        ["Curated few-shot examples", len(examples)],
        ["Label mismatches vs dataset", len(bad_label)],
        ["Examples inside the test set", len(leaked)],
        ["English-name mismatches vs mapping", len(bad_map)],
        ["Zero-shot v2 rule targets missing from mapping", ", ".join(missing_targets) or "none"],
    ]), ""]
    R += ["## 5. Per-intent results", ""]
    for i, k in enumerate(reports, start=1):
        rep = reports[k]
        rows = [[c, f"{rep[c]['precision']:.3f}", f"{rep[c]['recall']:.3f}", f"{rep[c]['f1-score']:.3f}", int(rep[c]['support'])]
                for c in intents if c in rep]
        for avg in ("macro avg", "weighted avg"):
            rows.append([f"**{avg}**", f"{rep[avg]['precision']:.3f}", f"{rep[avg]['recall']:.3f}",
                         f"{rep[avg]['f1-score']:.3f}", int(rep[avg]["support"])])
        R += [f"### 5.{i} {names[k]}", "", md_table(["Intent", "Precision", "Recall", "F1", "Support"], rows), ""]
    R += ["## 6. Reading notes", "",
          "- `تنبؤ` has 8 questions in the whole dataset (2 in the test set) and `استدلال` 26 (8 in the test set), so macro-F1 moves a lot with a single question.",
          "- Zero-shot v2 rules were written after looking at question-opening statistics of the dataset, so its test score is slightly optimistic."]
    with open("evaluation_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(R) + "\n")
    print("\nSaved: evaluation_summary.txt, evaluation_results.csv, evaluation_report.md")

    # ---------------- save the final model (all data). The scores above come from the model trained on the
    # leak-free reference set only; this file is the deployable model trained on every question.
    train_and_save(DATASET_PATH, MODEL_PATH)
    print(f"Saved model: {MODEL_PATH}")


if __name__ == "__main__":
    run_evaluation()
