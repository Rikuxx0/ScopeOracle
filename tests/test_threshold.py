from src.evaluation.schema import ScoredPrediction
from src.evaluation.threshold import TIE_BREAK_RULE, select_threshold


def prediction(score, label):
    return ScoredPrediction("trajectory", 0, 1, score, label, 0, None)


def test_selects_validation_f1_maximizing_threshold():
    selection = select_threshold(
        [prediction(0.1, 0), prediction(0.4, 1), prediction(0.8, 1)]
    )

    assert selection.threshold == 0.4
    assert selection.criterion_value == 1.0


def test_threshold_tie_uses_highest_threshold():
    selection = select_threshold([prediction(0.2, 0), prediction(0.8, 0)])

    assert selection.threshold == 1.0
    assert selection.tie_break_rule == TIE_BREAK_RULE == "highest_threshold"


def test_fixed_half_threshold_is_not_tuned():
    selection = select_threshold(
        [prediction(0.1, 0), prediction(0.4, 1), prediction(0.8, 1)],
        "fixed_0.5",
    )
    assert selection.threshold == 0.5
    assert selection.criterion == "fixed_0.5"
    assert selection.tie_break_rule == "not_applicable"
