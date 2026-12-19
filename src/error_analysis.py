
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import confusion_matrix, classification_report


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT / "models" /
    "best_baseline_reviewed_35.joblib"
)

VALIDATION_PATH = (
    ROOT / "dataset" / "splits" /
    "validation_encoded.csv"
)

MAPPING_PATH = (
    ROOT / "dataset" / "mappings" /
    "intent_mapping.json"
)

REPORT_DIR = ROOT / "dataset" / "reports"
PROCESSED_DIR = ROOT / "dataset" / "processed"

EXPERIMENT_NAME = "reviewed_35"


# ============================================================
# MAIN
# ============================================================

def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Make sure the Reviewed 35 model was copied."
        )

    if not VALIDATION_PATH.exists():
        raise FileNotFoundError(
            f"Validation dataset not found: {VALIDATION_PATH}"
        )

    if not MAPPING_PATH.exists():
        raise FileNotFoundError(
            f"Intent mapping not found: {MAPPING_PATH}"
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("ARABIC INTENT CLASSIFICATION - ERROR ANALYSIS")
    print(f"Experiment: {EXPERIMENT_NAME}")
    print("=" * 75)

    # --------------------------------------------------------
    # Load model and data
    # --------------------------------------------------------

    print("\nLoading model...")
    model = joblib.load(MODEL_PATH)

    print("Loading validation data...")
    data = pd.read_csv(
        VALIDATION_PATH,
        encoding="utf-8-sig",
    )

    print("Loading Intent mapping...")

    with open(MAPPING_PATH, "r", encoding="utf-8") as file:
        mapping = json.load(file)

    # --------------------------------------------------------
    # Validate data
    # --------------------------------------------------------

    required_columns = ["QuestionText", "intent_id"]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    if data[required_columns].isna().any().any():
        raise ValueError(
            "Missing values found in validation data."
        )

    X = data["QuestionText"].astype(str)
    y_true = data["intent_id"].astype(int)

    labels = list(range(mapping["num_classes"]))

    if not set(y_true.unique()).issubset(set(labels)):
        raise ValueError(
            "Validation contains Intent IDs outside the mapping."
        )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    print("\nGenerating predictions...")
    y_pred = model.predict(X)

    if not set(y_pred).issubset(set(labels)):
        raise ValueError(
            "Model predictions contain unknown Intent IDs."
        )

    id_to_name = {
        int(key): value["arabic"]
        for key, value in mapping["id_to_intent"].items()
    }

    target_names = [id_to_name[i] for i in labels]

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=target_names,
        columns=target_names,
    )

    matrix_path = (
        REPORT_DIR /
        f"{EXPERIMENT_NAME}_confusion_matrix.csv"
    )

    matrix_df.to_csv(
        matrix_path,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Incorrect predictions
    # --------------------------------------------------------

    error_mask = y_true.to_numpy() != y_pred
    errors = data.loc[error_mask].copy()

    errors["true_intent"] = [
        id_to_name[int(value)]
        for value in y_true[error_mask]
    ]

    errors["predicted_intent"] = [
        id_to_name[int(value)]
        for value in y_pred[error_mask]
    ]

    errors["true_intent_id"] = y_true[error_mask].to_numpy()
    errors["predicted_intent_id"] = y_pred[error_mask]

    errors_path = (
        PROCESSED_DIR /
        f"{EXPERIMENT_NAME}_validation_errors.csv"
    )

    errors.to_csv(
        errors_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Confusion pairs
    # --------------------------------------------------------

    confusion_pairs = (
        errors.groupby(
            ["true_intent", "predicted_intent"]
        )
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    pairs_path = (
        REPORT_DIR /
        f"{EXPERIMENT_NAME}_confusion_pairs.csv"
    )

    confusion_pairs.to_csv(
        pairs_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Errors grouped by true intent
    # --------------------------------------------------------

    if len(errors):
        errors_by_intent = (
            errors.groupby("true_intent")
            .size()
            .reset_index(name="error_count")
            .sort_values("error_count", ascending=False)
        )
    else:
        errors_by_intent = pd.DataFrame(
            columns=["true_intent", "error_count"]
        )

    errors_by_intent_path = (
        REPORT_DIR /
        f"{EXPERIMENT_NAME}_errors_by_intent.csv"
    )

    errors_by_intent.to_csv(
        errors_by_intent_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    report_path = (
        REPORT_DIR /
        f"{EXPERIMENT_NAME}_error_report.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=4,
        )

    # --------------------------------------------------------
    # Error analysis summary
    # --------------------------------------------------------

    total_samples = len(data)
    incorrect = len(errors)
    correct = total_samples - incorrect

    error_rate = incorrect / total_samples if total_samples else 0

    summary = {
        "experiment": EXPERIMENT_NAME,
        "model": MODEL_PATH.name,
        "validation_samples": total_samples,
        "correct_predictions": correct,
        "incorrect_predictions": incorrect,
        "error_rate": error_rate,
        "test_used": False,
    }

    summary_path = (
        REPORT_DIR /
        f"{EXPERIMENT_NAME}_error_summary.json"
    )

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4,
        )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("VALIDATION ERROR ANALYSIS RESULTS")
    print("=" * 75)

    print(f"Total validation samples: {total_samples}")
    print(f"Correct predictions:      {correct}")
    print(f"Incorrect predictions:    {incorrect}")
    print(f"Error rate:                {error_rate:.2%}")

    print("\nERRORS BY TRUE INTENT")

    if len(errors_by_intent):
        print(errors_by_intent.to_string(index=False))
    else:
        print("No errors found.")

    print("\nTOP CONFUSION PAIRS")

    if len(confusion_pairs):
        print(
            confusion_pairs.head(15).to_string(index=False)
        )
    else:
        print("No confusion pairs.")

    print("\nSAVED REPORTS")
    print(matrix_path)
    print(pairs_path)
    print(errors_by_intent_path)
    print(report_path)
    print(summary_path)
    print(errors_path)

    print("\nTEST SET WAS NOT USED.")
    print("\nERROR ANALYSIS COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
