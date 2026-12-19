import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "dataset" / "AAFAQ_Dataset_utf_formatted.csv"
REPORT_DIR = ROOT / "dataset" / "reports"
PROCESSED_DIR = ROOT / "dataset" / "processed"

EXPECTED_COLUMNS = [
    "QuestionID", "QuestionText", "QuestionParticle",
    "QuestionParticleType", "QuestionType", "List",
    "AnswerType", "Intent", "CognitiveLevel", "Category",
    "ComplexityLevel", "Subjectivity", "TemporalContext",
    "PurposeContext", "AnswerSourceText", "Answer",
]


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    duplicate_ids = int(df["QuestionID"].duplicated().sum())
    duplicate_rows = int(df.duplicated().sum())
    duplicate_text_rows = int(df["QuestionText"].duplicated().sum())

    missing_values = df.isnull().sum().to_dict()
    intent_distribution = df["Intent"].value_counts().to_dict()

    grouped = df.groupby("QuestionText").agg(
        record_count=("QuestionID", "size"),
        intent_count=("Intent", "nunique"),
        intents=("Intent", lambda x: sorted(set(x))),
    )

    duplicate_groups = grouped[grouped["record_count"] > 1]
    conflicting_groups = grouped[grouped["intent_count"] > 1]

    conflicting_questions = conflicting_groups.index.tolist()

    clean_df = (
        df[~df["QuestionText"].isin(conflicting_questions)]
        .drop_duplicates(subset="QuestionText", keep="first")
        .copy()
    )

    report = {
        "dataset": DATA_PATH.name,
        "original_rows": len(df),
        "original_columns": len(df.columns),
        "missing_columns": missing_columns,
        "missing_values": missing_values,
        "duplicate_question_ids": duplicate_ids,
        "duplicate_full_rows": duplicate_rows,
        "duplicate_question_text_rows": duplicate_text_rows,
        "duplicate_text_groups": len(duplicate_groups),
        "conflicting_text_groups": len(conflicting_groups),
        "clean_unique_questions": len(clean_df),
        "removed_records": len(df) - len(clean_df),
        "num_intents": int(df["Intent"].nunique()),
        "intent_distribution": {
            str(k): int(v) for k, v in intent_distribution.items()
        },
    }

    duplicate_groups.reset_index().to_csv(
        REPORT_DIR / "duplicate_questions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    conflicting_groups.reset_index().to_csv(
        REPORT_DIR / "conflicting_questions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    clean_df.to_csv(
        PROCESSED_DIR / "aafaq_clean.csv",
        index=False,
        encoding="utf-8-sig",
    )

    with open(REPORT_DIR / "data_audit.json", "w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=4)

    print("=" * 55)
    print("AAFAQ DATA AUDIT COMPLETED")
    print("=" * 55)
    print(f"Original rows: {len(df)}")
    print(f"Original columns: {len(df.columns)}")
    print(f"Unique intents: {df['Intent'].nunique()}")
    print(f"Duplicate text groups: {len(duplicate_groups)}")
    print(f"Conflicting groups: {len(conflicting_groups)}")
    print(f"Clean questions: {len(clean_df)}")
    print("\nIntent distribution:")
    for intent, count in sorted(
        intent_distribution.items(), key=lambda item: item[1], reverse=True
    ):
        print(f"  {intent}: {count}")

    print("\nGenerated files:")
    print(f"  {REPORT_DIR / 'data_audit.json'}")
    print(f"  {REPORT_DIR / 'duplicate_questions.csv'}")
    print(f"  {REPORT_DIR / 'conflicting_questions.csv'}")
    print(f"  {PROCESSED_DIR / 'aafaq_clean.csv'}")


if __name__ == "__main__":
    main()
