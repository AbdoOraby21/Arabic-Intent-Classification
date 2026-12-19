
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "best_baseline_reviewed_36.joblib"
TEST_PATH = ROOT / "dataset" / "splits" / "test_encoded.csv"
MAPPING_PATH = ROOT / "dataset" / "mappings" / "intent_mapping.json"
REPORT_DIR = ROOT / "dataset" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model = joblib.load(MODEL_PATH)

    test = pd.read_csv(TEST_PATH, encoding="utf-8-sig")

    with open(MAPPING_PATH, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    X_test = test["QuestionText"].astype(str)
    y_test = test["intent_id"].astype(int)

    predictions = model.predict(X_test)

    labels = list(range(mapping["num_classes"]))

    target_names = [
        mapping["id_to_intent"][str(i)]["arabic"]
        for i in labels
    ]

    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test, predictions,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y_test, predictions,
        labels=labels,
        average="weighted",
        zero_division=0,
    )

    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    print("=" * 65)
    print("FINAL TEST SET EVALUATION")
    print("=" * 65)

    print(f"Test samples: {len(test)}")
    print(f"Accuracy:     {accuracy:.4f}")
    print(f"Macro-F1:     {macro_f1:.4f}")
    print(f"Weighted-F1:  {weighted_f1:.4f}")

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            predictions,
            labels=labels,
            target_names=target_names,
            zero_division=0,
        )
    )

    report_path = REPORT_DIR / "final_test_report.json"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=4)

    errors = test.copy()
    errors["true_intent"] = [
        mapping["id_to_intent"][str(i)]["arabic"]
        for i in y_test
    ]
    errors["predicted_intent"] = [
        mapping["id_to_intent"][str(i)]["arabic"]
        for i in predictions
    ]
    errors["correct"] = predictions == y_test.to_numpy()

    errors_path = REPORT_DIR / "final_test_predictions.csv"
    errors.to_csv(errors_path, index=False, encoding="utf-8-sig")

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=target_names,
        columns=target_names,
    )

    matrix_path = REPORT_DIR / "final_test_confusion_matrix.csv"
    matrix_df.to_csv(matrix_path, encoding="utf-8-sig")

    print("\nSAVED:")
    print(report_path)
    print(errors_path)
    print(matrix_path)

    print("\nTEST EVALUATION COMPLETED.")
    print("Do not use this test set to tune the model.")


if __name__ == "__main__":
    main()
