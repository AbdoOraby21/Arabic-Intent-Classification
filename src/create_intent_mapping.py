import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT / "dataset" / "splits" / "train.csv"
OUTPUT_PATH = ROOT / "dataset" / "mappings" / "intent_mapping.json"

INTENT_LABELS = [
    ("معلوماتي", "Informational"),
    ("تفسير", "Interpretation"),
    ("شرح", "Explanation"),
    ("رأي", "Opinion"),
    ("اقتراح", "Suggestion"),
    ("مقارنة", "Comparison"),
    ("اختيار", "Selection"),
    ("حساب", "Calculation"),
    ("تعريف", "Definition"),
    ("تخطيط", "Planning"),
    ("إعراب", "Grammatical Analysis"),
    ("ترتيب", "Ordering"),
    ("استدلال", "Inference"),
    ("تنبؤ", "Prediction"),
]


def main():
    df = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig")

    actual_labels = set(df["Intent"].unique())
    expected_labels = {arabic for arabic, _ in INTENT_LABELS}

    if actual_labels != expected_labels:
        raise ValueError(
            f"Intent mismatch. Missing: {expected_labels - actual_labels}; "
            f"Unexpected: {actual_labels - expected_labels}"
        )

    mapping = {
        "num_classes": len(INTENT_LABELS),
        "label_source": "Original Arabic AAFAQ Intent labels",
        "id_to_intent": {
            str(index): {
                "arabic": arabic,
                "english": english,
            }
            for index, (arabic, english) in enumerate(INTENT_LABELS)
        },
        "intent_to_id": {
            arabic: index
            for index, (arabic, _) in enumerate(INTENT_LABELS)
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(mapping, file, ensure_ascii=False, indent=4)

    print("INTENT MAPPING CREATED")
    print("=" * 45)

    for index, (arabic, english) in enumerate(INTENT_LABELS):
        count = int((df["Intent"] == arabic).sum())
        print(f"{index:2} | {arabic:12} | {english:22} | Train: {count}")

    print("\nTotal classes:", len(INTENT_LABELS))
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
