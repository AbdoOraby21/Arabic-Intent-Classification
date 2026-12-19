
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REPORT_PATH = (
    ROOT / "dataset" / "reports" /
    "baseline_reviewed_35_validation_report.json"
)

EXPERIMENT_NAME = "REVIEWED 35"


def main():
    if not REPORT_PATH.exists():
        raise FileNotFoundError(
            f"Validation report not found: {REPORT_PATH}"
        )

    report = json.loads(
        REPORT_PATH.read_text(encoding="utf-8")
    )

    rows = [
        (name, values)
        for name, values in report.items()
        if isinstance(values, dict)
        and "f1-score" in values
        and name not in ("macro avg", "weighted avg", "micro avg")
    ]

    if not rows:
        raise ValueError("No class-wise metrics found in report.")

    rows.sort(key=lambda item: item[1]["f1-score"])

    print("=" * 85)
    print(f"{EXPERIMENT_NAME} - CLASS-WISE VALIDATION PERFORMANCE")
    print("=" * 85)

    print(
        "{:<18} {:>11} {:>11} {:>11} {:>10}".format(
            "INTENT",
            "PRECISION",
            "RECALL",
            "F1-SCORE",
            "SUPPORT",
        )
    )

    print("-" * 85)

    for name, values in rows:
        support = int(values["support"])
        f1 = values["f1-score"]

        warnings = []

        if support <= 10:
            warnings.append("LOW SUPPORT")

        if f1 < 0.70:
            warnings.append("WEAK F1")

        warning = "  " + ", ".join(warnings) if warnings else ""

        print(
            "{:<18} {:>11.4f} {:>11.4f} {:>11.4f} {:>10d}{}".format(
                name,
                values["precision"],
                values["recall"],
                f1,
                support,
                warning,
            )
        )

    print("\n" + "=" * 85)
    print("OVERALL VALIDATION PERFORMANCE")
    print("=" * 85)

    print(f"Accuracy:    {report['accuracy']:.4f}")
    print(f"Macro-F1:    {report['macro avg']['f1-score']:.4f}")
    print(f"Weighted-F1: {report['weighted avg']['f1-score']:.4f}")

    print("\n" + "=" * 85)
    print("LOW SUPPORT INTENTS (SUPPORT <= 10)")
    print("=" * 85)

    low_support = [
        (name, int(values["support"]))
        for name, values in rows
        if values["support"] <= 10
    ]

    if low_support:
        for name, support in low_support:
            print(f"{name}: {support} validation samples")
    else:
        print("No low-support intents found.")

    print("\n" + "=" * 85)
    print("WEAK INTENTS (F1 < 0.70)")
    print("=" * 85)

    weak_intents = [
        (name, values["f1-score"], int(values["support"]))
        for name, values in rows
        if values["f1-score"] < 0.70
    ]

    if weak_intents:
        for name, f1, support in weak_intents:
            print(
                f"{name}: F1={f1:.4f}, Support={support}"
            )
    else:
        print("No intents below F1=0.70.")

    print("\n" + "=" * 85)
    print("INTENTS BELOW F1=0.85")
    print("=" * 85)

    for name, values in rows:
        if values["f1-score"] < 0.85:
            print(
                f"{name}: "
                f"F1={values['f1-score']:.4f}, "
                f"Support={int(values['support'])}"
            )

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
