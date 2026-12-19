import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "dataset" / "processed" / "aafaq_clean.csv"
REPORT_DIR = ROOT / "dataset" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

columns = [
    "Intent",
    "AnswerType",
    "QuestionType",
    "QuestionParticle"
]

for column in columns:
    print("\n" + "=" * 75)
    print(f"INTENT VS {column.upper()}")
    print("=" * 75)

    table = pd.crosstab(
        df["Intent"],
        df[column],
        margins=False
    )

    print(table.to_string())

    table.to_csv(
        REPORT_DIR / f"intent_vs_{column.lower()}.csv",
        encoding="utf-8-sig"
    )

print("\n" + "=" * 75)
print("INTENT SAMPLE COUNTS")
print("=" * 75)

print(df["Intent"].value_counts().to_string())

print("\nReports saved successfully.")
