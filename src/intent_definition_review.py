import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "dataset" / "processed" / "aafaq_clean.csv"
OUTPUT_PATH = ROOT / "dataset" / "reports" / "intent_definition_samples.csv"

SAMPLE_SIZE = 15
RANDOM_STATE = 42

df = pd.read_csv(DATA_PATH)

required_columns = ["QuestionText", "Intent", "AnswerType"]

missing = [col for col in required_columns if col not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

samples = []

for intent, group in df.groupby("Intent"):
    n = min(SAMPLE_SIZE, len(group))

    sample = group.sample(
        n=n,
        random_state=RANDOM_STATE
    ).copy()

    sample.insert(0, "ReviewStatus", "Pending")
    sample.insert(1, "SuggestedIntent", "")
    sample.insert(2, "ReviewNotes", "")

    samples.append(sample)

result = pd.concat(samples, ignore_index=True)

result = result.sort_values(
    by=["Intent", "QuestionText"]
).reset_index(drop=True)

result.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("=" * 65)
print("INTENT DEFINITION REVIEW")
print("=" * 65)

print(f"Total dataset rows: {len(df)}")
print(f"Number of intents: {df['Intent'].nunique()}")
print(f"Review samples: {len(result)}")

print("\nSamples per intent:")
print(result.groupby("Intent").size().to_string())

print(f"\nSaved to: {OUTPUT_PATH}")