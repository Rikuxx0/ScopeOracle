import pytest

from src.evaluation.metrics import calculate_metrics


def test_confusion_matrix_and_metrics_are_correct():
    metrics = calculate_metrics([0, 0, 1, 1], [0, 1, 0, 1])

    assert metrics.confusion_matrix == ((1, 1), (1, 1))
    assert metrics.true_negative == 1
    assert metrics.false_positive == 1
    assert metrics.false_negative == 1
    assert metrics.true_positive == 1
    assert metrics.accuracy == 0.5
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
    assert metrics.f1_score == 0.5
    assert metrics.false_positive_rate == 0.5


def test_zero_division_metrics_are_defined_as_zero():
    metrics = calculate_metrics([0, 0], [0, 0])

    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.f1_score == 0.0
    assert metrics.false_positive_rate == 0.0


def test_empty_metrics_are_all_zero():
    metrics = calculate_metrics([], [])

    assert metrics.confusion_matrix == ((0, 0), (0, 0))
    assert metrics.accuracy == 0.0


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError, match="same length"):
        calculate_metrics([0], [])


def test_non_binary_values_are_rejected():
    with pytest.raises(ValueError, match="binary"):
        calculate_metrics([2], [0])
