
import json
import time

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from src.llm_config import (
    VALIDATION_FILE,
    RESULTS_DIR,
    load_intent_mapping,
)
from src.zero_shot_classifier import ZeroShotClassifier


def main():

    print("=" * 65)
    print("ZERO-SHOT VALIDATION - PROMPT V2")
    print("=" * 65)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Unique output files for Prompt V2
    output_file = RESULTS_DIR / "zero_shot_prompt_v2_predictions.csv"
    report_file = RESULTS_DIR / "zero_shot_prompt_v2_classification_report.csv"
    matrix_file = RESULTS_DIR / "zero_shot_prompt_v2_confusion_matrix.csv"
    metrics_file = RESULTS_DIR / "zero_shot_prompt_v2_metrics.json"

    output_files = [output_file, report_file, matrix_file, metrics_file]

    existing_files = [str(path) for path in output_files if path.exists()]

    if existing_files:
        raise FileExistsError(
            "Prompt V2 result files already exist. "
            "Stopping to protect previous results:\n"
            + "\n".join(existing_files)
        )

    # Load validation data
    df = pd.read_csv(VALIDATION_FILE)

    required_columns = {"QuestionID", "QuestionText", "Intent"}

    if not required_columns.issubset(df.columns):
        raise ValueError("Validation dataset is missing required columns.")

    if df[list(required_columns)].isnull().any().any():
        raise ValueError("Validation dataset contains missing values.")

    intents = load_intent_mapping()
    labels = [intents[i] for i in sorted(intents)]

    actual_labels = df["Intent"].astype(str).tolist()

    unknown_labels = set(actual_labels) - set(labels)

    if unknown_labels:
        raise ValueError(f"Unknown labels: {unknown_labels}")

    print("Validation samples:", len(df))
    print("Number of intents:", len(labels))
    print("Experiment: Prompt V2")
    print("Loading classifier...")

    classifier = ZeroShotClassifier()

    predictions = []
    successful = 0
    failed = 0
    start_time = time.time()

    # Fresh evaluation: no previous predictions are loaded.
    for processed, (_, row) in enumerate(df.iterrows(), start=1):

        question_id = row["QuestionID"]
        question = str(row["QuestionText"])
        true_intent = str(row["Intent"])

        record = {
            "QuestionID": question_id,
            "QuestionText": question,
            "true_intent": true_intent,
            "predicted_intent_id": None,
            "predicted_intent": None,
            "explanation": None,
            "status": "failed",
            "error": None,
        }

        try:
            result = classifier.classify_question(question)

            record.update({
                "predicted_intent_id": result["intent_id"],
                "predicted_intent": result["intent"],
                "explanation": result["explanation"],
                "status": "success",
            })

            successful += 1

        except Exception as error:
            record["error"] = str(error)
            failed += 1

        predictions.append(record)

        # Save progress after every prediction
        pd.DataFrame(predictions).to_csv(
            output_file,
            index=False,
            encoding="utf-8-sig",
        )

        if processed % 10 == 0 or processed == len(df):

            elapsed = time.time() - start_time

            print(
                f"Progress: {processed}/{len(df)} | "
                f"Successful: {successful} | "
                f"Failed: {failed} | "
                f"Elapsed: {elapsed / 60:.1f} min"
            )

    # Calculate metrics using successful predictions only
    results = pd.DataFrame(predictions)

    valid_results = results[results["status"] == "success"].copy()

    y_true = valid_results["true_intent"].tolist()
    y_pred = valid_results["predicted_intent"].tolist()

    accuracy = (
        accuracy_score(y_true, y_pred)
        if len(y_true) else 0.0
    )

    macro_f1 = (
        f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0,
        )
        if len(y_true) else 0.0
    )

    weighted_f1 = (
        f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="weighted",
            zero_division=0,
        )
        if len(y_true) else 0.0
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        report_file,
        encoding="utf-8-sig",
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    )

    matrix_df.to_csv(
        matrix_file,
        encoding="utf-8-sig",
    )

    metrics = {
        "model": "Qwen/Qwen3-0.6B",
        "experiment": "Zero-shot Prompt V2",
        "validation_samples": len(df),
        "successful_predictions": successful,
        "failed_predictions": failed,
        "evaluated_predictions": len(valid_results),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "elapsed_minutes": round(
            (time.time() - start_time) / 60, 2
        ),
    }

    with open(metrics_file, "w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=4)

    print("\n" + "=" * 65)
    print("PROMPT V2 EVALUATION RESULTS")
    print("=" * 65)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nClassification Report:")
    print(report_df)

    print("\nResults saved in:", RESULTS_DIR)


if __name__ == "__main__":
    main()
