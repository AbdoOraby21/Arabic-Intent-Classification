
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent

# Use the reviewed dataset, not the original clean dataset.
INPUT_PATH = ROOT / "dataset" / "processed" / "aafaq_clean_reviewed.csv"
OUTPUT_DIR = ROOT / "dataset" / "splits"

RANDOM_STATE = 42
TEST_SIZE = 0.30
VALIDATION_RATIO_IN_TEMP = 0.50


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH, encoding="utf-8-sig")

    required_columns = {"QuestionID", "QuestionText", "Intent"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df["QuestionID"].duplicated().any():
        raise ValueError("Duplicate QuestionID detected.")

    if df["QuestionText"].duplicated().any():
        raise ValueError("Duplicate questions detected before splitting.")

    if df["Intent"].isnull().any():
        raise ValueError("Missing Intent labels detected.")

    # Every class must have enough samples for both stratified splits.
    counts = df["Intent"].value_counts()

    if counts.min() < 3:
        raise ValueError(
            "At least one Intent has fewer than 3 samples. "
            "Stratified splitting cannot proceed safely."
        )

    train_df, temp_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["Intent"],
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=VALIDATION_RATIO_IN_TEMP,
        random_state=RANDOM_STATE,
        stratify=temp_df["Intent"],
    )

    splits = {
        "train": train_df,
        "validation": val_df,
        "test": test_df,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, split_df in splits.items():
        split_df = split_df.sample(
            frac=1,
            random_state=RANDOM_STATE,
        ).reset_index(drop=True)

        split_df.to_csv(
            OUTPUT_DIR / f"{name}.csv",
            index=False,
            encoding="utf-8-sig",
        )

        splits[name] = split_df

    # Verify no question appears in multiple splits.
    question_sets = {
        name: set(split_df["QuestionText"])
        for name, split_df in splits.items()
    }

    for first, second in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]:
        overlap = question_sets[first] & question_sets[second]

        if overlap:
            raise ValueError(
                f"Data leakage detected: {first} vs {second}: {len(overlap)}"
            )

    # Verify all reviewed Intent classes exist in all splits.
    expected_classes = set(df["Intent"].unique())

    for name, split_df in splits.items():
        actual_classes = set(split_df["Intent"].unique())

        if actual_classes != expected_classes:
            raise ValueError(
                f"Missing Intent classes in {name}: "
                f"{expected_classes - actual_classes}"
            )

    print("=" * 55)
    print("REVIEWED DATASET SPLITTING COMPLETED")
    print("=" * 55)

    print(f"Source: {INPUT_PATH}")
    print(f"Total rows: {len(df)}")

    for name, split_df in splits.items():
        print(f"{name.upper():12} {len(split_df):5} rows")

    print("\nINTENT DISTRIBUTION PER SPLIT:")

    distribution = pd.DataFrame({
        name: split_df["Intent"].value_counts()
        for name, split_df in splits.items()
    }).fillna(0).astype(int)

    print(distribution.to_string())

    print("\nLEAKAGE CHECK: PASSED")
    print("INTENT COVERAGE CHECK: PASSED")
    print("RANDOM STATE:", RANDOM_STATE)

    print("\nSaved files:")
    for name in splits:
        print(OUTPUT_DIR / f"{name}.csv")


if __name__ == "__main__":
    main()
