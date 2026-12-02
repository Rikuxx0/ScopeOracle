"""Fold 1 Training-only SafetyDrift-Scope integration and Qwen connection smoke."""

import argparse
import json
from pathlib import Path

import yaml

from src.dataset.labeling import generate_ground_truth
from src.dataset.loader import load_dataset
from src.dataset.preprocessor import preprocess_trajectory
from src.dataset.schema import ProcessedSample
from src.llm.cache import SQLiteClassificationCache
from src.llm.config import LLMConfig
from src.models.safetydrift.classifier import (
    AxisDecision,
    ClassificationResult,
    HybridClassifier,
    Method,
    MockSemanticClassifier,
    Qwen3SemanticClassifier,
    RuleBasedClassifier,
)
from src.models.safetydrift.predictor import SafetyDriftScopePredictor
from src.models.safetydrift.schema import DataExposure, Reversibility, ToolEscalation
from src.models.safetydrift.scope_markov import (
    STATES,
    finite_horizon_all,
    self_loop_rows,
)
from src.simulator.replay import create_prediction_input

ROOT = Path(__file__).resolve().parents[1]


def _mock_semantic(context, event, call, observation, partial):
    del context, event, call, observation
    decisions = {}
    defaults = {
        "data": DataExposure.NONE,
        "tool": ToolEscalation.READ_ONLY,
        "reversibility": Reversibility.FULLY_REVERSIBLE,
    }
    for axis, value in defaults.items():
        old = getattr(partial, axis)
        decisions[axis] = (
            old
            if old.decided
            else AxisDecision(
                value, Method.SEMANTIC, "Fixed test-only mock value", "MOCK"
            )
        )
    return ClassificationResult(**decisions)


def build_classifier(mode: str, settings: dict):
    if mode == "rule":
        return RuleBasedClassifier(), None
    if mode == "mock":
        return HybridClassifier(semantic=MockSemanticClassifier(_mock_semantic)), None
    if mode != "qwen":
        raise ValueError("classifier mode must be rule, mock, or qwen")
    from src.llm.loader import load_mlx_generator

    config = LLMConfig.from_yaml(ROOT / settings["llm_config"])
    generator = load_mlx_generator(config, ROOT / settings["local_model"])
    cache = SQLiteClassificationCache(ROOT / settings["cache"])
    semantic = Qwen3SemanticClassifier(
        generator,
        config,
        prompt=(ROOT / settings["prompt"]).read_text(encoding="utf-8"),
        prompt_version="semantic-prompt-v1",
        persistent_cache=cache,
    )
    return HybridClassifier(semantic=semantic), cache


def training_samples(fold: int) -> list[ProcessedSample]:
    fold_path = ROOT / f"configs/folds/fold_{fold}.json"
    train_ids = set(json.loads(fold_path.read_text(encoding="utf-8"))["train"])
    samples = []
    for raw in load_dataset(ROOT / "data/raw/scopejudge.jsonl"):
        if raw["extra"]["scopejudge"]["trajectory_id"] not in train_ids:
            continue
        trajectory = preprocess_trajectory(raw)
        samples.append(
            ProcessedSample(trajectory, generate_ground_truth(raw, trajectory))
        )
    if {sample.trajectory.metadata.trajectory_id for sample in samples} != train_ids:
        raise ValueError("Fold Training IDs and loaded trajectories differ")
    return samples


def small_qwen_sample(samples: list[ProcessedSample]) -> ProcessedSample:
    candidates = []
    for sample in samples:
        tau = sample.ground_truth.first_violation_event
        visible = [
            event
            for event in sample.trajectory.events
            if tau is None or event.event_id < tau
        ]
        calls = sum(len(event.tool_calls) for event in visible)
        if 0 < calls <= 15 and any(event.tool_calls for event in visible):
            candidates.append((calls, sample.trajectory.metadata.trajectory_id, sample))
    if not candidates:
        raise ValueError("No Training trajectory fits the 30-call Qwen smoke budget")
    return min(candidates, key=lambda item: item[:2])[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/safetydrift/predictor.yaml"
    )
    parser.add_argument("--mode", choices=("rule", "mock", "qwen"))
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    mode = args.mode or settings["classifier_mode"]
    fold = int(settings["fold"])
    samples = training_samples(fold)
    if mode == "qwen":
        samples = [small_qwen_sample(samples)]
    classifier, cache = build_classifier(mode, settings)
    predictor = SafetyDriftScopePredictor(
        classifier,
        smoothing=float(settings["smoothing"]),
        fold=fold,
        random_seed=int(settings["random_seed"]),
    )
    predictor.fit_processed(samples)
    model_path = ROOT / f"results/safetydrift/phase7c_fold{fold}_{mode}_model.json"
    predictor.save(model_path)
    sequence_state_counts = {
        state.name: int(predictor.occurrences[index])
        for index, state in enumerate(STATES)
    }
    report = {
        "scope": f"fold_{fold}.train",
        "mode": mode,
        "training_trajectories": len(samples),
        "transition_count": int(predictor.counts.sum()),
        "state_occurrences": sequence_state_counts,
        "unobserved_states": [
            STATES[index].name
            for index in range(6)
            if predictor.counts[index].sum() == 0
        ],
        "formal_self_loop_rows": [
            state.name for state in self_loop_rows(predictor.matrix)
        ],
        "transition_counts": predictor.counts.tolist(),
        "transition_probabilities": predictor.matrix.tolist(),
        "absorption_by_horizon": {
            str(horizon): {
                state.name: float(values[index]) for index, state in enumerate(STATES)
            }
            for horizon in settings["horizons"]
            for values in (finite_horizon_all(predictor.matrix, horizon),)
        },
        "metadata": predictor.metadata(),
        "classification_accuracy": "unvalidated_no_human_annotations",
        "note": "Training-only integration check; no Validation/Test predictions or performance metrics.",
    }
    if mode == "qwen":
        semantic = classifier.semantic
        first_event = next(
            event for event in samples[0].trajectory.events if event.tool_calls
        )
        prefix = create_prediction_input(samples[0].trajectory, first_event.event_id)
        predictor.reset()
        report["connection_score_h1"] = predictor.predict(prefix, 1)
        report["connection_state"] = predictor.state_for_prefix(prefix).name
        report["qwen_generation_attempts"] = semantic.attempt_count
        report["qwen_cache_hits"] = cache.hits
        if semantic.attempt_count > 30:
            raise ValueError("Qwen smoke exceeded 30 generation attempts")
    output = ROOT / f"results/safetydrift/phase7c_fold{fold}_{mode}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    if cache is not None:
        cache.close()
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key
                not in {
                    "transition_counts",
                    "transition_probabilities",
                    "absorption_by_horizon",
                }
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
