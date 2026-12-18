"""Evaluation metrics computed from real model predictions.

Labels are the union of gold and predicted labels. Undefined ratios
(no true/false positives) follow the common ``zero_division=0`` convention.
Macro averages are taken over every label in that union; weighted F1 is
weighted by gold support.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ClassMetrics:
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    n_samples: int
    labels: tuple[str, ...]
    confusion_matrix: dict[str, dict[str, int]]
    per_class: dict[str, ClassMetrics]


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _round(value: float) -> float:
    return round(value, 4)


def compute_metrics(y_true: list[str], y_pred: list[str]) -> EvaluationResult:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if not y_true:
        raise ValueError("Cannot evaluate an empty dataset.")

    n_samples = len(y_true)
    labels = tuple(sorted(set(y_true) | set(y_pred)))

    confusion_matrix: dict[str, dict[str, int]] = {
        gold: {predicted: 0 for predicted in labels} for gold in labels
    }
    for gold, predicted in zip(y_true, y_pred):
        confusion_matrix[gold][predicted] += 1

    accuracy = _ratio(sum(1 for t, p in zip(y_true, y_pred) if t == p), n_samples)

    per_class: dict[str, ClassMetrics] = {}
    for label in labels:
        true_positive = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        false_positive = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        false_negative = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        support = sum(1 for t in y_true if t == label)

        precision = _ratio(true_positive, true_positive + false_positive)
        recall = _ratio(true_positive, true_positive + false_negative)
        f1 = _ratio(2 * precision * recall, precision + recall)
        per_class[label] = ClassMetrics(
            precision=_round(precision),
            recall=_round(recall),
            f1=_round(f1),
            support=support,
        )

    macro_precision = sum(m.precision for m in per_class.values()) / len(labels)
    macro_recall = sum(m.recall for m in per_class.values()) / len(labels)
    macro_f1 = sum(m.f1 for m in per_class.values()) / len(labels)
    weighted_f1 = sum(m.f1 * m.support for m in per_class.values()) / n_samples

    return EvaluationResult(
        accuracy=_round(accuracy),
        macro_precision=_round(macro_precision),
        macro_recall=_round(macro_recall),
        macro_f1=_round(macro_f1),
        weighted_f1=_round(weighted_f1),
        n_samples=n_samples,
        labels=labels,
        confusion_matrix=confusion_matrix,
        per_class=per_class,
    )
