"""List label inconsistencies in the reviewed dataset for MANUAL review.

AAFAQ labels follow the question's opening words. When one opening pattern is
split between two intents, either the pattern is genuinely ambiguous or some
rows are mislabelled. Nothing is changed automatically.
Output: dataset/reports/label_conflicts.csv
"""
from pathlib import Path

import pandas as pd

from src.text_utils import normalize

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "dataset" / "processed" / "aafaq_clean_reviewed.csv"
OUT = ROOT / "dataset" / "reports" / "label_conflicts.csv"


def main():
    d = pd.read_csv(SRC, encoding="utf-8-sig")
    d["prefix"] = d["QuestionText"].map(normalize).str.split().str[0]
    rows = []
    for prefix, g in d.groupby("prefix"):
        if len(g) < 10:
            continue
        vc = g["Intent"].value_counts()
        if len(vc) < 2:
            continue
        top, top_n = vc.index[0], vc.iloc[0]
        for intent, n in vc.iloc[1:].items():
            if n / len(g) >= 0.15:          # a substantial second label
                for _, r in g[g["Intent"] == intent].iterrows():
                    rows.append({"QuestionID": r.QuestionID, "QuestionText": r.QuestionText,
                                 "current_intent": intent, "prefix": prefix,
                                 "prefix_majority": top,
                                 "prefix_split": f"{top}:{top_n} / {intent}:{n}"})
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"{len(out)} rows flagged -> {OUT}")
    print(out.groupby(["prefix", "prefix_split"]).size().sort_values(ascending=False).head(15).to_string())


if __name__ == "__main__":
    main()
