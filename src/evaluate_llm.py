"""Evaluate the LLM intent classifier on validation (or test with --final).

  python -m src.evaluate_llm --mode zero_shot
  python -m src.evaluate_llm --mode retrieval --k 8
  python -m src.evaluate_llm --mode retrieval --split test --final   # once, at the end

Never reads the test split unless --final is given, and never overwrites old
result files.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from src.intent_classifier import ExampleRetriever, RankClassifier, load_labels

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "dataset" / "splits"
OUT = ROOT / "results" / "llm"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["zero_shot", "retrieval"], default="zero_shot")
    ap.add_argument("--split", choices=["validation", "test"], default="validation")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="quick smoke test")
    ap.add_argument("--length-normalize", action="store_true")
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    if args.split == "test" and not args.final:
        raise SystemExit("Refusing to touch the test split without --final.")

    from src.llm_engine import LLMEngine  # imported late: needs torch/transformers

    labels = load_labels()
    df = pd.read_csv(SPLITS / f"{args.split}.csv", encoding="utf-8-sig")
    if args.limit:
        df = df.sample(args.limit, random_state=0)

    retriever = None
    if args.mode == "retrieval":
        retriever = ExampleRetriever(pd.read_csv(SPLITS / "train.csv", encoding="utf-8-sig"))

    engine = LLMEngine()
    engine.load_model()
    clf = RankClassifier(engine, labels, retriever, args.k, args.length_normalize)

    name = args.name or f"{args.mode}{'_k' + str(args.k) if retriever else ''}_{args.split}"
    OUT.mkdir(parents=True, exist_ok=True)
    files = {s: OUT / f"{name}_{s}" for s in ("predictions.csv", "report.csv", "confusion.csv", "metrics.json")}
    if any(p.exists() for p in files.values()):
        raise SystemExit(f"Result files for '{name}' already exist; pick another --name.")

    rows, t0 = [], time.perf_counter()
    for i, r in enumerate(df.itertuples(), 1):
        s = clf.scores(r.QuestionText)
        pred = max(s, key=s.get)
        rows.append({"QuestionID": r.QuestionID, "QuestionText": r.QuestionText,
                     "true": r.Intent, "pred": pred})
        if i % 50 == 0:
            print(f"{i}/{len(df)}  running acc="
                  f"{sum(x['true'] == x['pred'] for x in rows) / i:.3f}", flush=True)
    elapsed = time.perf_counter() - t0

    res = pd.DataFrame(rows)
    y, p = res["true"], res["pred"]
    metrics = {
        "mode": args.mode, "split": args.split, "k": args.k if retriever else 0,
        "n": len(res), "accuracy": accuracy_score(y, p),
        "macro_f1": f1_score(y, p, labels=labels, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, p, labels=labels, average="weighted", zero_division=0),
        "distinct_predicted_labels": int(p.nunique()),
        "seconds": round(elapsed, 1),
    }
    res.to_csv(files["predictions.csv"], index=False, encoding="utf-8-sig")
    pd.DataFrame(classification_report(y, p, labels=labels, output_dict=True,
                                       zero_division=0)).T.to_csv(files["report.csv"], encoding="utf-8-sig")
    pd.DataFrame(confusion_matrix(y, p, labels=labels), index=labels,
                 columns=labels).to_csv(files["confusion.csv"], encoding="utf-8-sig")
    files["metrics.json"].write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
