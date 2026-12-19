"""Create train / validation / test splits (~70/15/15).

Fixes over the previous version:
  * GROUPED split: questions that are identical after diacritic/punctuation
    normalisation always land in the same split (no near-duplicate leakage).
  * Stratified by Intent as far as the groups allow.
  * Writes Arabic labels only (QuestionID, QuestionText, Intent); ids are
    derived later by encode_dataset.py from intent_mapping.json.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.text_utils import normalize

ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = ROOT / "dataset" / "processed" / "aafaq_clean_reviewed.csv"
OUTPUT_DIR = ROOT / "dataset" / "splits"
SEED = 42


def main():
    df = pd.read_csv(INPUT_PATH, encoding="utf-8-sig")
    assert df["QuestionID"].is_unique and df["Intent"].notna().all()
    df["_group"] = df["QuestionText"].map(normalize)

    # stage 1: ~1/7 -> test ; stage 2: ~1/6 of the rest -> validation
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    rest_idx, test_idx = next(sgkf.split(df, df["Intent"], df["_group"]))
    rest, test = df.iloc[rest_idx], df.iloc[test_idx]

    sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(sgkf.split(rest, rest["Intent"], rest["_group"]))
    train, val = rest.iloc[train_idx], rest.iloc[val_idx]

    splits = {"train": train, "validation": val, "test": test}
    groups = {k: set(v["_group"]) for k, v in splits.items()}
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        assert not groups[a] & groups[b], f"leakage between {a} and {b}"

    labels = set(df["Intent"])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        missing = labels - set(part["Intent"])
        if missing:
            print(f"WARNING: {name} has no examples of {sorted(missing)}")
        part = part.drop(columns="_group").sample(frac=1, random_state=SEED)
        part.to_csv(OUTPUT_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")

    print("rows:", {k: len(v) for k, v in splits.items()}, "total", len(df))
    print(pd.DataFrame({k: v["Intent"].value_counts() for k, v in splits.items()})
          .fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
