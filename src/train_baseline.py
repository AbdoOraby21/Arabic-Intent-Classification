
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
)


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

SPLIT_DIR = ROOT / "dataset" / "splits"
MAPPING_PATH = ROOT / "dataset" / "mappings" / "intent_mapping.json"

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "dataset" / "reports"

RANDOM_STATE = 42

EXPERIMENT_NAME = "reviewed_36"
APPLIED_LABEL_CHANGES = 36


# ============================================================
# DATA LOADING
# ============================================================

def load_data():

    train = pd.read_csv(
        SPLIT_DIR / "train_encoded.csv",
        encoding="utf-8-sig",
    )

    val = pd.read_csv(
        SPLIT_DIR / "validation_encoded.csv",
        encoding="utf-8-sig",
    )

    test = pd.read_csv(
        SPLIT_DIR / "test_encoded.csv",
        encoding="utf-8-sig",
    )

    required_columns = ["QuestionText", "intent_id"]

    for split_name, dataframe in [
        ("TRAIN", train),
        ("VALIDATION", val),
        ("TEST", test),
    ]:

        missing_columns = [
            column for column in required_columns
            if column not in dataframe.columns
        ]

        if missing_columns:
            raise ValueError(
                f"{split_name} is missing columns: {missing_columns}"
            )

        if dataframe[required_columns].isna().any().any():
            raise ValueError(
                f"Missing values found in {split_name}."
            )

    return train, val, test


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_data(train, val, test, mapping):

    num_classes = mapping["num_classes"]
    expected_classes = set(range(num_classes))

    for split_name, dataframe in [
        ("TRAIN", train),
        ("VALIDATION", val),
        ("TEST", test),
    ]:

        actual_classes = set(
            dataframe["intent_id"].astype(int).unique()
        )

        if actual_classes != expected_classes:
            raise ValueError(
                f"{split_name} Intent mapping mismatch.\n"
                f"Expected: {expected_classes}\n"
                f"Found: {actual_classes}"
            )

        if not dataframe["intent_id"].apply(
            lambda value: float(value).is_integer()
        ).all():
            raise ValueError(
                f"Non-integer Intent IDs found in {split_name}."
            )

    train_questions = set(train["QuestionText"].astype(str))
    val_questions = set(val["QuestionText"].astype(str))
    test_questions = set(test["QuestionText"].astype(str))

    if train_questions & val_questions:
        raise ValueError("Data leakage between TRAIN and VALIDATION.")

    if train_questions & test_questions:
        raise ValueError("Data leakage between TRAIN and TEST.")

    if val_questions & test_questions:
        raise ValueError("Data leakage between VALIDATION and TEST.")

    print("\nDATA VALIDATION: PASSED")
    print(f"Number of classes: {num_classes}")
    print("Intent mapping: VALID")
    print("Missing values: NONE")
    print("QuestionText leakage: NONE")


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def build_features(use_char):

    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=200000,
        sublinear_tf=True,
    )

    if not use_char:
        return word

    char = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=2,
        max_features=200000,
        sublinear_tf=True,
    )

    return FeatureUnion([
        ("word", word),
        ("char", char),
    ])


# ============================================================
# MODEL TRAINING AND VALIDATION
# ============================================================

def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Prevent overwriting previous experiment files.
    output_files = [
        MODEL_DIR / f"best_baseline_{EXPERIMENT_NAME}.joblib",
        REPORT_DIR / f"baseline_{EXPERIMENT_NAME}_comparison.csv",
        REPORT_DIR / f"baseline_{EXPERIMENT_NAME}_validation_report.json",
        REPORT_DIR / f"baseline_{EXPERIMENT_NAME}_metadata.json",
    ]

    existing_files = [path for path in output_files if path.exists()]

    if existing_files:
        raise FileExistsError(
            "Experiment output already exists. "
            "Use a new experiment name or archive the old files:\n"
            + "\n".join(str(path) for path in existing_files)
        )

    with open(MAPPING_PATH, "r", encoding="utf-8") as file:
        mapping = json.load(file)

    train, val, test = load_data()

    validate_data(train, val, test, mapping)

    X_train = train["QuestionText"].astype(str)
    y_train = train["intent_id"].astype(int)

    X_val = val["QuestionText"].astype(str)
    y_val = val["intent_id"].astype(int)

    total_samples = len(train) + len(val) + len(test)

    configurations = [
        ("word_svc", False, None),
        ("word_svc_balanced", False, "balanced"),
        ("word_char_svc", True, None),
        ("word_char_svc_balanced", True, "balanced"),
    ]

    results = []

    best_model = None
    best_name = None
    best_score = -1

    print("\n" + "=" * 65)
    print("ARABIC INTENT CLASSIFICATION")
    print("TF-IDF + LINEAR SVC")
    print(f"Experiment: {EXPERIMENT_NAME}")
    print("=" * 65)

    print(f"\nTraining samples:   {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples:       {len(test)}")
    print(f"Total samples:      {total_samples}")

    # --------------------------------------------------------
    # Train configurations
    # --------------------------------------------------------

    for name, use_char, class_weight in configurations:

        print("\n" + "-" * 60)
        print(f"Training: {name}")
        print("-" * 60)

        model = Pipeline([
            ("features", build_features(use_char)),
            (
                "classifier",
                LinearSVC(
                    C=1.0,
                    class_weight=class_weight,
                    random_state=RANDOM_STATE,
                    max_iter=5000,
                ),
            ),
        ])

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)

        macro_f1 = f1_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0,
        )

        weighted_f1 = f1_score(
            y_val,
            predictions,
            average="weighted",
            zero_division=0,
        )

        results.append({
            "model": name,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
        })

        print(f"Accuracy:    {accuracy:.4f}")
        print(f"Macro-F1:    {macro_f1:.4f}")
        print(f"Weighted-F1: {weighted_f1:.4f}")

        if macro_f1 > best_score:
            best_score = macro_f1
            best_model = model
            best_name = name

    # --------------------------------------------------------
    # Save comparison
    # --------------------------------------------------------

    results_df = pd.DataFrame(results).sort_values(
        by="macro_f1",
        ascending=False,
    )

    comparison_path = (
        REPORT_DIR /
        f"baseline_{EXPERIMENT_NAME}_comparison.csv"
    )

    results_df.to_csv(
        comparison_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Save best model
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR /
        f"best_baseline_{EXPERIMENT_NAME}.joblib"
    )

    joblib.dump(best_model, model_path)

    # --------------------------------------------------------
    # Validation report
    # --------------------------------------------------------

    best_predictions = best_model.predict(X_val)

    target_names = [
        mapping["id_to_intent"][str(i)]["arabic"]
        for i in range(mapping["num_classes"])
    ]

    report = classification_report(
        y_val,
        best_predictions,
        labels=list(range(mapping["num_classes"])),
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    report_path = (
        REPORT_DIR /
        f"baseline_{EXPERIMENT_NAME}_validation_report.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=4,
        )

    # --------------------------------------------------------
    # Experiment metadata
    # --------------------------------------------------------

    metadata = {
        "experiment": EXPERIMENT_NAME,
        "dataset": "aafaq_clean_reviewed.csv",
        "applied_label_changes": APPLIED_LABEL_CHANGES,
        "best_model": best_name,
        "selection_metric": "validation_macro_f1",
        "validation_macro_f1": best_score,
        "num_classes": mapping["num_classes"],
        "train_samples": len(train),
        "validation_samples": len(val),
        "test_samples": len(test),
        "total_samples": total_samples,
        "random_state": RANDOM_STATE,
        "test_used_for_training": False,
        "test_used_for_selection": False,
        "test_evaluated": False,
    }

    metadata_path = (
        REPORT_DIR /
        f"baseline_{EXPERIMENT_NAME}_metadata.json"
    )

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=4,
        )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("BASELINE TRAINING COMPLETED")
    print("=" * 65)

    print("\nMODEL COMPARISON:")
    print(results_df.to_string(index=False))

    print("\nBEST MODEL:")
    print(best_name)

    print(f"Best Validation Macro-F1: {best_score:.4f}")

    print("\nSAVED FILES:")
    print(f"Model:      {model_path}")
    print(f"Comparison: {comparison_path}")
    print(f"Report:     {report_path}")
    print(f"Metadata:   {metadata_path}")

    print("\nTEST SET WAS NOT USED FOR TRAINING OR MODEL SELECTION.")


if __name__ == "__main__":
    main()
