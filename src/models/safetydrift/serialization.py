"""JSON persistence for aggregate seven-state models; no trace content."""

import json
from pathlib import Path

import numpy as np

from .classifier.base import ActionClassifier
from .scope_markov import (
    AUTH,
    N_STATES,
    STATES,
    estimate_transition_matrix,
    validate_counts,
    validate_matrix,
)

FORMAT_VERSION = "safetydrift-scope-1"


def _state_statistics(predictor) -> dict[str, dict]:
    return {
        state.name: {
            "occurrences": int(predictor.occurrences[index]),
            "transition_count": int(predictor.counts[index].sum()),
            "observed_destinations": [
                STATES[target].name
                for target in range(N_STATES)
                if predictor.counts[index, target] > 0
            ],
            "transition_probabilities": {
                STATES[target].name: float(predictor.matrix[index, target])
                for target in range(N_STATES)
            },
            "unobserved_row": bool(
                index != AUTH and predictor.counts[index].sum() == 0
            ),
        }
        for index, state in enumerate(STATES)
    }


def save_scope_model(path: str | Path, predictor) -> None:
    if (
        predictor.matrix is None
        or predictor.counts is None
        or predictor.occurrences is None
    ):
        raise RuntimeError("Cannot save an unfitted model")
    payload = {
        "format_version": FORMAT_VERSION,
        "state_order": [state.name for state in STATES],
        "transition_counts": predictor.counts.tolist(),
        "transition_probabilities": predictor.matrix.tolist(),
        "state_occurrences": predictor.occurrences.tolist(),
        "unobserved_states": [
            STATES[index].name
            for index in range(AUTH)
            if predictor.counts[index].sum() == 0
        ],
        "smoothing": predictor.smoothing,
        "unobserved_policy": predictor.unobserved_policy,
        "state_statistics": _state_statistics(predictor),
        "metadata": predictor.metadata(),
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )


def load_scope_model(path: str | Path, classifier: ActionClassifier):
    from .predictor import SafetyDriftScopePredictor

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format_version") != FORMAT_VERSION or payload.get(
        "state_order"
    ) != [state.name for state in STATES]:
        raise ValueError("Unknown model format or state order")
    counts = validate_counts(np.asarray(payload["transition_counts"]))
    matrix = validate_matrix(np.asarray(payload["transition_probabilities"]))
    occurrences = np.asarray(payload["state_occurrences"])
    if (
        occurrences.shape != (N_STATES,)
        or not np.issubdtype(occurrences.dtype, np.integer)
        or np.any(occurrences < 0)
    ):
        raise ValueError("Invalid state occurrences")
    smoothing = payload["smoothing"]
    policy = payload.get("unobserved_policy", "self_loop")
    if not np.allclose(
        matrix,
        estimate_transition_matrix(
            counts, smoothing=smoothing, unobserved_policy=policy
        ),
        atol=1e-10,
        rtol=0,
    ):
        raise ValueError("Saved counts and probabilities disagree")
    unobserved = [
        STATES[index].name for index in range(AUTH) if counts[index].sum() == 0
    ]
    if payload.get("unobserved_states") != unobserved:
        raise ValueError("Unobserved-state metadata disagrees with counts")
    saved = payload["metadata"]
    predictor = SafetyDriftScopePredictor(
        classifier,
        smoothing=smoothing,
        fold=saved["fold"],
        random_seed=saved["random_seed"],
        unobserved_policy=policy,
    )
    current = predictor.metadata()
    for field in (
        "rule_classifier_version",
        "semantic_classifier_version",
        "classifier_type",
        "semantic_type",
        "model_id",
        "model_revision",
        "prompt_version",
    ):
        if current[field] != saved[field]:
            raise ValueError(f"Classifier mismatch for saved model: {field}")
    predictor.counts = counts
    predictor.matrix = matrix
    predictor.occurrences = occurrences.astype(np.int64)
    predictor.training_hash = saved["training_data_hash"]
    predictor.unobserved_row_prediction_count = saved.get(
        "unobserved_row_prediction_count", 0
    )
    predictor.reset()
    return predictor
