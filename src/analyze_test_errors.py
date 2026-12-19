
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "dataset" / "reports"

path = REPORT_DIR / "final_test_predictions.csv"
df = pd.read_csv(path, encoding="utf-8-sig")

errors = df[df["correct"] == False].copy()

print("=" * 65)
print("FINAL TEST ERROR ANALYSIS")
print("=" * 65)

print(f"\nTotal test samples: {len(df)}")
print(f"Correct predictions: {len(df) - len(errors)}")
print(f"Incorrect predictions: {len(errors)}")
print(f"Error rate: {len(errors) / len(df):.2%}")

print("\nTOP CONFUSION PAIRS")
print("-" * 65)

pairs = (
    errors.groupby(["true_intent", "predicted_intent"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

print(pairs.to_string(index=False))

print("\nERRORS BY TRUE INTENT")
print("-" * 65)

by_intent = (
    errors.groupby("true_intent")
    .size()
    .sort_values(ascending=False)
)

print(by_intent.to_string())

output = REPORT_DIR / "final_test_errors_only.csv"
errors.to_csv(output, index=False, encoding="utf-8-sig")

pairs.to_csv(
    REPORT_DIR / "final_test_confusion_pairs.csv",
    index=False,
    encoding="utf-8-sig",
)

print("\nSaved:")
print(output)
print(REPORT_DIR / "final_test_confusion_pairs.csv")
