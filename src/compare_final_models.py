
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
)


ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models"
SPLIT_DIR = ROOT / "dataset" / "splits"
REPORT_DIR = ROOT / "dataset" / "reports"

MODELS = {
    "reviewed_35": MODEL_DIR / "best_baseline_reviewed_35.joblib",
    "reviewed_36": MODEL_DIR / "best_baseline_reviewed_36.joblib",
}


def main():

    test = pd.read_csv(
        SPLIT_DIR / "test_encoded.csv",
        encoding="utf-8-sig",
    )

    X_test = test["QuestionText"].astype(str)
    y_test = test["intent_id"].astype(int)

    results = []
    predictions_data = pd.DataFrame({
        "QuestionText": X_test,
        "true_intent_id": y_test,
    })

    for name, model_path in MODELS.items():

        if not model_path.exists():
            raise FileNotFoundError(model_path)

        model = joblib.load(model_path)
        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )

        weighted_f1 = f1_score(
            y_test,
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

        predictions_data[f"{name}_prediction"] = predictions

        predictions_data[f"{name}_correct"] = (
            predictions == y_test.to_numpy()
        )

        print(f"\n{name.upper()}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro-F1: {macro_f1:.4f}")
        print(f"Weighted-F1: {weighted_f1:.4f}")

    results_df = pd.DataFrame(results).sort_values(
        "macro_f1",
        ascending=False,
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        REPORT_DIR / "reviewed_35_vs_36_test_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    predictions_data.to_csv(
        REPORT_DIR / "reviewed_35_vs_36_test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)
    print(results_df.to_string(index=False))

    print("\nComparison saved successfully.")


if __name__ == "__main__":
    main()
