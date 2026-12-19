import pandas as pd
from pathlib import Path

path = Path("dataset/processed/validation_errors.csv")
df = pd.read_csv(path, encoding="utf-8-sig")

print("=" * 90)
print("VALIDATION MISCLASSIFIED QUESTIONS")
print("=" * 90)

for i, row in df.iterrows():
    print(f"\nERROR #{i + 1}")
    print(f"Question: {row['QuestionText']}")
    print(f"True Intent: {row['true_intent']}")
    print(f"Predicted Intent: {row['predicted_intent']}")
    print("-" * 90)

print(f"\nTotal errors: {len(df)}")
