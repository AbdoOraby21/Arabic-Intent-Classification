import pytest

from app.services.evaluation import compute_metrics


def test_perfect_predictions() -> None:
    result = compute_metrics(["a", "b", "b"], ["a", "b", "b"])
    assert result.accuracy == 1.0
    assert result.macro_precision == 1.0
    assert result.macro_recall == 1.0
    assert result.macro_f1 == 1.0
    assert result.weighted_f1 == 1.0
    assert result.n_samples == 3
    assert result.labels == ("a", "b")
    assert result.confusion_matrix["b"]["b"] == 2
    assert result.per_class["a"].support == 1


def test_mixed_predictions_match_hand_computed_values() -> None:
    result = compute_metrics(["a", "a", "b", "c"], ["a", "b", "b", "c"])

    assert result.accuracy == 0.75
    assert result.per_class["a"].precision == 1.0
    assert result.per_class["a"].recall == 0.5
    assert result.per_class["a"].f1 == 0.6667
    assert result.per_class["a"].support == 2
    assert result.per_class["b"].precision == 0.5
    assert result.per_class["b"].recall == 1.0
    assert result.per_class["c"].f1 == 1.0

    assert result.macro_precision == 0.8333
    assert result.macro_recall == 0.8333
    assert result.macro_f1 == 0.7778
    assert result.weighted_f1 == 0.75

    assert result.confusion_matrix["a"] == {"a": 1, "b": 1, "c": 0}
    assert result.confusion_matrix["b"] == {"a": 0, "b": 1, "c": 0}
    assert result.confusion_matrix["c"] == {"a": 0, "b": 0, "c": 1}


def test_labels_seen_only_in_predictions_are_included() -> None:
    result = compute_metrics(["a"], ["b"])
    assert result.labels == ("a", "b")
    assert result.accuracy == 0.0
    assert result.per_class["b"].support == 0
    assert result.per_class["b"].precision == 0.0


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_metrics([], [])
    with pytest.raises(ValueError):
        compute_metrics(["a"], ["a", "b"])
