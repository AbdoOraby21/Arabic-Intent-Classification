"""Rebuild the cleaned dataset from the raw AAFAQ Arrow file.

Single source of truth for labels: the Arabic intent NAME. The raw file stores
integer ids in the *original AAFAQ order*, which is NOT the order used in
dataset/mappings/intent_mapping.json, so numeric ids must never be copied
between the two. Ids are derived from names only at encoding time.

Cleaning (reproduces the 5,009 -> 4,640 reduction):
  * question texts that appear with different intents are dropped (5 groups)
  * exact duplicate question texts keep the first row (364 rows)

Output: dataset/processed/aafaq_clean.csv  (QuestionID, QuestionText, Intent)
"""
from pathlib import Path

import pandas as pd
import pyarrow as pa

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "dataset" / "raw" / "aafaq_dataset.arrow"
OUT = ROOT / "dataset" / "processed" / "aafaq_clean.csv"

# Raw AAFAQ id -> Arabic label (verified against question samples per class).
RAW_ID_TO_NAME = {
    0: "إعراب", 1: "اختيار", 2: "استدلال", 3: "اقتراح", 4: "تخطيط",
    5: "ترتيب", 6: "تعريف", 7: "تفسير", 8: "تنبؤ", 9: "حساب",
    10: "رأي", 11: "شرح", 12: "معلوماتي", 13: "مقارنة",
}


def read_raw() -> pd.DataFrame:
    with open(RAW, "rb") as f:
        try:
            table = pa.ipc.open_stream(f).read_all()
        except pa.ArrowInvalid:
            f.seek(0)
            table = pa.ipc.open_file(f).read_all()
    return table.to_pandas()[["QuestionID", "QuestionText", "Intent"]]


def main():
    df = read_raw()
    df["Intent"] = df["Intent"].map(RAW_ID_TO_NAME)
    assert df["Intent"].notna().all(), "unknown raw intent id"

    n_intents = df.groupby("QuestionText")["Intent"].nunique()
    conflicting = set(n_intents[n_intents > 1].index)
    df = df[~df["QuestionText"].isin(conflicting)]
    df = df.drop_duplicates("QuestionText", keep="first").reset_index(drop=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"conflicting groups dropped : {len(conflicting)}")
    print(f"rows written               : {len(df)} -> {OUT}")
    print(df["Intent"].value_counts().to_string())


if __name__ == "__main__":
    main()
