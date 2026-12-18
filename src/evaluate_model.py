
import json
import time
import pandas as pd
import torch

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)

from src.model_engine import QwenArabicEngine, BASE_DIR


# =========================
# Paths and Configuration
# =========================

DATASET_PATH = BASE_DIR / "dataset" / "splits" / "aafaq_split.csv"
RESULTS_DIR = BASE_DIR / "results"

LABELS = list(range(14))

METHODS = ["zero_shot", "few_shot"]


# =========================
# Evaluation
# =========================

def evaluate_method(engine, test_data, method):

    predictions = []
    total_time = 0.0

    print(f"\nStarting {method.upper()} evaluation...")
    print(f"Test samples: {len(test_data)}")

    for index, row in enumerate(test_data.itertuples(index=False), start=1):

        start_time = time.perf_counter()

        result = engine.predict(
            question=row.question,
            method=method
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start_time
        total_time += elapsed

        predicted_intent = result.get("intent")

        valid = (
            predicted_intent is not None
            and predicted_intent in LABELS
        )

        predictions.append({
            "sample_id": row.sample_id,
            "question": row.question,
            "true_intent": row.intent,
            "predicted_intent": predicted_intent,
            "predicted_intent_name": result.get("intent_name"),
            "explanation": result.get("explanation"),
            "raw_output": result.get("raw_output"),
            "valid": valid,
            "inference_time_seconds": round(elapsed, 4)
        })

        if index % 10 == 0 or index == len(test_data):
            print(
                f"Progress: {index}/{len(test_data)} "
                f"({index / len(test_data) * 100:.1f}%)"
            )

    return predictions, total_time


# =========================
# Metrics
# =========================

def calculate_metrics(predictions):

    y_true = [item["true_intent"] for item in predictions]

    # Invalid predictions count as incorrect.
    y_pred = [
        item["predicted_intent"]
        if item["valid"]
        else -1
        for item in predictions
    ]

    accuracy = accuracy_score(y_true, y_pred)

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=LABELS,
            average="macro",
            zero_division=0
        )
    )

    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=LABELS,
            average="weighted",
            zero_division=0
        )
    )

    return {
        "accuracy": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "invalid_predictions": sum(
            not item["valid"] for item in predictions
        ),
        "total_samples": len(predictions)
    }


# =========================
# Detailed Reports
# =========================

def create_reports(predictions, mapping, method):

    y_true = [item["true_intent"] for item in predictions]

    y_pred = [
        item["predicted_intent"]
        if item["valid"]
        else -1
        for item in predictions
    ]

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=LABELS,
            zero_division=0
        )
    )

    per_class = pd.DataFrame({
        "intent_id": LABELS,
        "intent_name": [mapping[str(i)] for i in LABELS],
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "support": support
    })

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS + [-1]
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=[str(i) for i in LABELS] + ["Invalid"],
        columns=[str(i) for i in LABELS] + ["Invalid"]
    )

    return per_class, matrix_df


# =========================
# Main
# =========================

def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading test dataset...")

    data = pd.read_csv(DATASET_PATH)

    test_data = data[data["split"] == "test"].copy()

    if len(test_data) != 928:
        raise ValueError(
            f"Expected 928 test samples, got {len(test_data)}"
        )

    print(f"Test samples: {len(test_data)}")

    # Load mapping
    mapping_path = (
        BASE_DIR / "dataset" / "mappings"
        / "intent_mapping_provisional.json"
    )

    with open(mapping_path, encoding="utf-8-sig") as file:
        mapping = json.load(file)

    if set(mapping.keys()) != {str(i) for i in LABELS}:
        raise ValueError("Mapping must contain all 14 intent IDs.")

    # Load model once
    engine = QwenArabicEngine()

    all_metrics = {}

    for method in METHODS:

        predictions, total_time = evaluate_method(
            engine,
            test_data,
            method
        )

        metrics = calculate_metrics(predictions)

        metrics["total_inference_time_seconds"] = round(
            total_time, 2
        )

        metrics["average_inference_time_seconds"] = round(
            total_time / len(predictions), 4
        )

        all_metrics[method] = metrics

        # Save predictions
        pd.DataFrame(predictions).to_csv(
            RESULTS_DIR / f"{method}_predictions.csv",
            index=False,
            encoding="utf-8-sig"
        )

        # Save detailed reports
        per_class, matrix = create_reports(
            predictions,
            mapping,
            method
        )

        per_class.to_csv(
            RESULTS_DIR / f"{method}_per_class_metrics.csv",
            index=False,
            encoding="utf-8-sig"
        )

        matrix.to_csv(
            RESULTS_DIR / f"{method}_confusion_matrix.csv",
            encoding="utf-8-sig"
        )

        print(f"\n{method.upper()} RESULTS")

        for key, value in metrics.items():
            print(f"{key}: {value}")

    # Save combined metrics
    with open(
        RESULTS_DIR / "evaluation_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_metrics,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\nEvaluation completed successfully.")
    print(f"Results saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()