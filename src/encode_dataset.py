
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SPLIT_DIR = ROOT / "dataset" / "splits"
MAPPING_PATH = ROOT / "dataset" / "mappings" / "intent_mapping.json"

SPLIT_NAMES = ["train", "validation", "test"]


def main():
    if not MAPPING_PATH.exists():
        raise FileNotFoundError(f"Mapping not found: {MAPPING_PATH}")

    with open(MAPPING_PATH, "r", encoding="utf-8") as file:
        mapping = json.load(file)

    intent_to_id = mapping["intent_to_id"]

    if len(set(intent_to_id.values())) != len(intent_to_id):
        raise ValueError("Duplicate IDs detected in intent mapping.")

    all_ids = set()

    for split_name in SPLIT_NAMES:
        input_path = SPLIT_DIR / f"{split_name}.csv"
        output_path = SPLIT_DIR / f"{split_name}_encoded.csv"

        if not input_path.exists():
            raise FileNotFoundError(f"Split not found: {input_path}")

        df = pd.read_csv(input_path, encoding="utf-8-sig")

        required = {"QuestionID", "QuestionText", "Intent"}
        missing = required - set(df.columns)

        if missing:
            raise ValueError(f"Missing columns in {split_name}: {missing}")

        if df["Intent"].isnull().any():
            raise ValueError(f"Missing Intent labels in {split_name}.")

        unknown_labels = set(df["Intent"].unique()) - set(intent_to_id)

        if unknown_labels:
            raise ValueError(
                f"Unknown intents in {split_name}: {unknown_labels}"
            )

        df["intent_id"] = df["Intent"].map(intent_to_id).astype(int)

        if df["intent_id"].isnull().any():
            raise ValueError(f"Encoding failure in {split_name}.")

        all_ids.add(len(df))

        df.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig",
        )

        print(f"{split_name.upper()}: {len(df)} rows")
        print(f"Unique intents: {df['Intent'].nunique()}")
        print(f"Saved: {output_path}\n")

    print("=" * 50)
    print("DATA ENCODING COMPLETED")
    print("=" * 50)
    print("Mapping classes:", len(intent_to_id))
    print("Total encoded rows:", sum(all_ids))
    print("All splits encoded successfully.")


if __name__ == "__main__":
    main()
