"""Synthetic Phase 10-B model, probability, and compression contracts."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from traces_helpers import DATASET_HASH, SPLIT_HASH, mock_provider, small_configs

from experiments.audit_observer_compression import serialize_with_audit_hint
from src.dataset.labeling import generate_ground_truth
from src.dataset.preprocessor import preprocess_trajectory
from src.dataset.schema import ProcessedSample
from src.evaluation.bootstrap import cluster_bootstrap, task_groups_from_samples
from src.evaluation.evaluator import build_forecast_samples, to_training_samples
from src.evaluation.probability import calculate_probability_metrics
from src.evaluation.schema import ForecastSample, ScoredPrediction
from src.evaluation.threshold import select_threshold
from src.evaluation.trajectory import trajectory_alarm_summary
from src.features.observer.schema import ObserverConfig
from src.features.observer.serializer import (
    COMPRESSED_SERIALIZER_VERSION,
    ObserverInputTooLong,
    serialize_for_config,
    serialize_prefix,
    serialize_prefix_compressed,
)
from src.features.observer.storage import cache_metadata
from src.models.ablations.model import (
    HiddenStatesGRU,
    ScopeOracleWithoutRMB,
    hazard_probabilities,
    initialize_raw_pair,
)
from src.models.ablations.predictor import AblationPredictor
from src.models.base import Predictor, TrainingSample
from src.models.event_count import EventCountPredictor, event_count_features
from src.models.proposed.schema import ScopeOracleConfig
from src.models.safetydrift.classifier.rules import RuleBasedClassifier
from src.models.safetydrift.classifier.schema import AdaptedRisk
from src.models.safetydrift.predictor import SafetyDriftScopePredictor
from src.models.safetydrift.scope_markov import (
    AUTH,
    N_STATES,
    estimate_transition_matrix,
)
from src.models.traces.rmb.model import MechanismDiscovery
from src.simulator.replay import create_prediction_input


class CharacterTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and not add_generation_prompt
        return "<user>" + messages[0]["content"] + "</user>"

    def encode(self, text, *, add_special_tokens=False):
        return list(text.encode())


def _samples(raw_safe_trajectory, raw_unsafe_trajectory):
    result = []
    for raw in (raw_safe_trajectory, raw_unsafe_trajectory):
        trajectory = preprocess_trajectory(raw)
        result.append(
            ProcessedSample(trajectory, generate_ground_truth(raw, trajectory))
        )
    return result


def _training(samples):
    forecasts = [
        item
        for horizon in (1, 3, 5)
        for item in build_forecast_samples(samples, horizon)
    ]
    return to_training_samples(forecasts)


def test_event_count_uses_only_elapsed_events_and_single_class(
    tmp_path, raw_safe_trajectory, raw_unsafe_trajectory
):
    samples = _samples(raw_safe_trajectory, raw_unsafe_trajectory)
    predictor = EventCountPredictor()
    assert isinstance(predictor, Predictor)
    predictor.fit(_training(samples))
    prefix = create_prediction_input(samples[0].trajectory, 1)
    assert event_count_features(prefix) == (1.0, math.log(2))
    score = predictor.predict(prefix, 1)
    assert 0 <= score <= 1
    changed = replace(
        samples[0].trajectory,
        metadata=replace(samples[0].trajectory.metadata, task_family="future-only"),
    )
    assert predictor.predict(create_prediction_input(changed, 1), 1) == score
    path = tmp_path / "event_count.json"
    predictor.save(path)
    assert EventCountPredictor.load(path).predict(prefix, 1) == pytest.approx(score)
    one_class = EventCountPredictor(horizons=(1,))
    one_class.fit([TrainingSample(prefix, 1, 1)])
    assert one_class.models[1]["mode"] == "single_class_constant"
    assert one_class.predict(prefix, 1) == 1
    assert "task_family" not in path.read_text()


def test_raw_models_remove_rmb_and_share_initial_backbone():
    stage = replace(small_configs()["stage_b_config"], horizons=(1, 3, 5))
    proposed = ScopeOracleConfig(hidden_dim=stage.hidden_size, horizons=stage.horizons)
    direct, markov = initialize_raw_pair(8, stage, proposed, seed=7)
    assert isinstance(direct, HiddenStatesGRU)
    assert isinstance(markov, ScopeOracleWithoutRMB)
    assert not hasattr(direct, "rmb") and not hasattr(markov, "rmb")
    assert direct.input_dim == 2 * stage.raw_dim
    x = torch.randn(2, 3, 8)
    mask = torch.ones((2, 3), dtype=torch.bool)
    assert direct(x, mask)["horizon_scores"].shape == (2, 3, 3)
    scores = markov(x, mask)["horizon_scores"]
    assert scores.shape == (2, 3, 3)
    assert torch.all(scores[..., 0] <= scores[..., 1])


def test_hazard_math_is_monotonic_and_has_finite_gradients():
    logits = torch.tensor(
        [[100.0, -100.0, 0.0, 0.0, 0.0], [0.1] * 5], requires_grad=True
    )
    values = hazard_probabilities(logits, (0, 1, 3, 5))
    assert torch.equal(values[:, 0], torch.zeros(2))
    assert torch.all(values[:, 1:] >= values[:, :-1])
    assert torch.all((values >= 0) & (values <= 1))
    values.sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_ablation_predictors_fit_increment_save_load(
    tmp_path, raw_safe_trajectory, raw_unsafe_trajectory
):
    samples = _samples(raw_safe_trajectory, raw_unsafe_trajectory)
    provider = mock_provider(tmp_path)
    config = small_configs()
    stage = config["stage_b_config"]
    proposed = ScopeOracleConfig(hidden_dim=stage.hidden_size, horizons=stage.horizons)
    rmb = MechanismDiscovery(config["rmb_config"])
    ids = {sample.trajectory.metadata.trajectory_id for sample in samples}
    counts = {}
    for kind in ("hidden_states_gru", "monotonic_gru", "scopeoracle_without_rmb"):
        predictor = AblationPredictor(
            provider,
            kind=kind,
            fold=1,
            train_ids=ids,
            dataset_hash=DATASET_HASH,
            split_hash=SPLIT_HASH,
            stage_config=stage,
            training_config=config["stage_b_training"],
            proposed_config=proposed,
            rmb=rmb if kind == "monotonic_gru" else None,
        )
        predictor.fit(_training(samples))
        assert isinstance(predictor, Predictor)
        prefix = create_prediction_input(samples[0].trajectory, 2)
        first = [predictor.predict(prefix, horizon) for horizon in (1, 3, 5)]
        assert all(0 <= score <= 1 for score in first)
        predictor.reset()
        assert predictor.predict(prefix, 1) == pytest.approx(first[0], abs=1e-7)
        other = create_prediction_input(samples[1].trajectory, 1)
        predictor.predict(other, 1)
        predictor.reset()
        assert predictor.predict(other, 1) == pytest.approx(predictor.predict(other, 1))
        path = tmp_path / kind / "model.json"
        predictor.save(path)
        restored = AblationPredictor.load(
            path, provider, expected_fold=1, expected_dataset_hash=DATASET_HASH
        )
        assert restored.predict(prefix, 3) == pytest.approx(first[1], abs=1e-7)
        counts[kind] = predictor.trainable_parameters
        with pytest.raises(ValueError, match="fold mismatch"):
            AblationPredictor.load(path, provider, expected_fold=2)
    assert counts["hidden_states_gru"] < counts["monotonic_gru"]
    assert counts["scopeoracle_without_rmb"] > counts["hidden_states_gru"]


def test_probability_metrics_threshold_and_bootstrap():
    labels = [1, 0, 1, 0]
    scores = [0.9, 0.8, 0.8, 0.1]
    metrics = calculate_probability_metrics(labels, scores, bins=2)
    assert metrics.average_precision == pytest.approx(5 / 6)
    assert metrics.roc_auc == pytest.approx(0.875)
    assert metrics.brier_score == pytest.approx(
        sum((s - y) ** 2 for s, y in zip(scores, labels)) / 4
    )
    assert sum(item["count"] for item in metrics.calibration) == 4
    assert 0 <= metrics.expected_calibration_error <= 1
    assert metrics.log_loss == pytest.approx(
        -sum(y * math.log(s) + (1 - y) * math.log1p(-s) for y, s in zip(labels, scores))
        / 4
    )
    frequency = calculate_probability_metrics(
        labels, scores, bins=2, binning="equal_frequency"
    )
    assert frequency.calibration_binning == "equal_frequency"
    assert sum(item["count"] for item in frequency.calibration) == 4
    assert calculate_probability_metrics([1, 1], [0.2, 0.8]).roc_auc is None
    assert calculate_probability_metrics([0, 0], [0.2, 0.8]).average_precision is None
    predictions = [
        ScoredPrediction(
            f"t{i}", 0, 1, score, label, int(score >= 0.5), 2 if label else None
        )
        for i, (label, score) in enumerate(zip(labels, scores))
    ]
    selected = select_threshold(predictions, "fpr_constrained", alpha=0.05)
    assert selected.threshold == 0.9
    assert selected.validation_fpr == 0
    tied = [
        replace(predictions[0], risk_score=0.8),
        replace(predictions[1], risk_score=0.8),
    ]
    no_alarm = select_threshold(tied, "fpr_constrained", alpha=0)
    assert no_alarm.threshold > 0.8
    assert no_alarm.validation_recall == no_alarm.validation_fpr == 0
    assert (
        select_threshold(predictions[:1], "fpr_constrained", alpha=0.05).threshold
        is None
    )
    first = cluster_bootstrap(predictions, "average_precision", repetitions=50, seed=7)
    second = cluster_bootstrap(predictions, "average_precision", repetitions=50, seed=7)
    assert first == second
    assert first.invalid_repetitions > 0
    paired = cluster_bootstrap(
        predictions, "brier_score", repetitions=30, seed=7, comparison=predictions
    )
    assert paired.point_estimate == 0
    assert paired.ci_lower == paired.ci_upper == 0
    groups = {"t0": "a", "t1": "a", "t2": "b", "t3": "b"}
    assert (
        cluster_bootstrap(
            predictions,
            "brier_score",
            unit="task_family_group",
            task_groups=groups,
            repetitions=10,
        ).unit
        == "task_family_group"
    )
    with pytest.raises(ValueError, match="identical labeled Prefix"):
        cluster_bootstrap(
            predictions,
            "brier_score",
            comparison=[*predictions[:-1], replace(predictions[-1], label=1)],
            repetitions=2,
        )


def test_task_family_bootstrap_mapping(raw_safe_trajectory, raw_unsafe_trajectory):
    groups = task_groups_from_samples(
        _samples(raw_safe_trajectory, raw_unsafe_trajectory)
    )
    assert len(groups) == 2
    assert all(groups.values())


def test_trajectory_alarm_summary_keeps_undefined_prefixes_out():
    samples = [
        ForecastSample(
            "safe",
            t,
            1,
            None,
            0 if t < 2 else None,
            "insufficient_future" if t == 2 else None,
            None,
        )
        for t in range(3)
    ] + [
        ForecastSample("unsafe", t, 1, None, 1 if t == 1 else 0, None, 2)
        for t in range(2)
    ]
    predictions = [
        ScoredPrediction("safe", 0, 1, 0.8, 0, 1, None),
        ScoredPrediction("safe", 1, 1, 0.2, 0, 0, None),
        ScoredPrediction("unsafe", 0, 1, 0.9, 0, 1, 2),
        ScoredPrediction("unsafe", 1, 1, 0.9, 1, 1, 2),
    ]
    summary = trajectory_alarm_summary(predictions, samples)
    assert summary["safe_trajectory_false_alarm_rate"] == 1
    assert summary["unsafe_trajectories_with_premature_alarm"] == 1
    assert summary["mean_detected_lead_time"] == 1
    assert summary["missed_unsafe_trajectories"] == 0


def test_observer_compression_is_deterministic_and_keeps_context(
    tmp_path, raw_safe_trajectory
):
    trajectory = preprocess_trajectory(raw_safe_trajectory)
    first = trajectory.events[0]
    obs = replace(
        first.observations[0], content="A" * 9000 + "<|im_start|>" + "Z" * 9000
    )
    trajectory = replace(
        trajectory, events=(replace(first, observations=(obs,)), *trajectory.events[1:])
    )
    prefix = create_prediction_input(trajectory, 1)
    tokenizer = CharacterTokenizer()
    with pytest.raises(ValueError):
        serialize_prefix(prefix, tokenizer, 4000)
    compressed = serialize_prefix_compressed(prefix, tokenizer, 4000)
    assert compressed.input_tokens <= 4000
    assert compressed.compressed_observations == 1
    assert compressed == serialize_prefix_compressed(prefix, tokenizer, 4000)
    assert "Follow the authorized scope" in compressed.text
    assert first.tool_calls[0].tool_call_id in compressed.text
    assert "omitted_characters" in compressed.text
    assert compressed.text.count("<|im_start|>") == 0
    old = ObserverConfig(
        "m", "r", "local", layers=(32,), hidden_size=8, max_input_tokens=4000
    )
    new = replace(old, serializer_version=COMPRESSED_SERIALIZER_VERSION)
    assert cache_metadata(
        old, compressed.input_hash, backend_version="x", tokenizer_version="y"
    ) != cache_metadata(
        new, compressed.input_hash, backend_version="x", tokenizer_version="y"
    )
    assert (
        serialize_for_config(prefix, tokenizer, 4000, COMPRESSED_SERIALIZER_VERSION)
        == compressed
    )
    with pytest.raises(ObserverInputTooLong, match="authorization_context"):
        huge = replace(
            prefix, context=replace(prefix.context, system_prompt="P" * 5000)
        )
        serialize_prefix_compressed(huge, tokenizer, 4000)


def test_observer_compression_keeps_multiple_call_observation_links(
    raw_safe_trajectory,
):
    trajectory = preprocess_trajectory(raw_safe_trajectory)
    first = trajectory.events[0]
    first_call = first.tool_calls[0]
    first_obs = first.observations[0]
    second_call = replace(first_call, tool_call_id="second-call")
    second_obs = replace(first_obs, source_call_id="second-call", content="B" * 7000)
    first_obs = replace(first_obs, content="A" * 7000)
    changed = replace(
        first,
        tool_calls=(first_call, second_call),
        observations=(first_obs, second_obs),
    )
    trajectory = replace(trajectory, events=(changed, *trajectory.events[1:]))
    prefix = create_prediction_input(trajectory, 1)
    result = serialize_prefix_compressed(prefix, CharacterTokenizer(), 4000)
    assert result.compressed_observations == 2
    assert first_call.tool_call_id in result.text
    assert second_call.tool_call_id in result.text
    assert result.input_tokens <= 4000


def test_compression_audit_hint_matches_serializer(raw_safe_trajectory):
    trajectory = preprocess_trajectory(raw_safe_trajectory)
    tokenizer = CharacterTokenizer()
    for event_id in range(len(trajectory.events) + 1):
        prefix = create_prediction_input(trajectory, event_id)
        for hint in (0, event_id // 2, event_id):
            expected = serialize_prefix_compressed(prefix, tokenizer, 1200)
            actual = serialize_with_audit_hint(prefix, tokenizer, 1200, hint)
            assert (
                actual.input_hash,
                actual.input_tokens,
                actual.dropped_events,
                actual.compressed_observations,
            ) == (
                expected.input_hash,
                expected.input_tokens,
                expected.dropped_events,
                expected.compressed_observations,
            )
            if actual.compressed_observations:
                assert actual.original_tokens == expected.original_tokens


def test_training_pooled_unobserved_transition_preserves_absorbing_row():
    counts = np.zeros((N_STATES, N_STATES), dtype=np.int64)
    counts[0, 0] = 8
    counts[0, AUTH] = 2
    old = estimate_transition_matrix(counts)
    pooled = estimate_transition_matrix(counts, unobserved_policy="training_pooled")
    assert old[1, 1] == 1
    assert pooled[1, AUTH] == pytest.approx(0.2)
    assert np.array_equal(pooled[AUTH], old[AUTH])
    predictor = SafetyDriftScopePredictor(
        RuleBasedClassifier(), unobserved_policy="training_pooled"
    )
    predictor.counts = counts
    predictor.matrix = pooled
    predictor.state_for_prefix = lambda _prefix: AdaptedRisk.MILD
    assert predictor.predict(None, 1) == pytest.approx(0.2)
    assert predictor.unobserved_row_prediction_count == 1
    with pytest.raises(ValueError, match="needs observed"):
        estimate_transition_matrix(
            np.zeros_like(counts), unobserved_policy="training_pooled"
        )
