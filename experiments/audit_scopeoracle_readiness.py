"""Read-only mechanical fold and cache inventory; no model inference or evaluation."""

import argparse
import json
import sqlite3
import statistics
import time

import yaml

from experiments.run_safetydrift import ROOT
from experiments.run_traces import _all_processed
from src.dataset.labeling import generate_forecast_label
from src.evaluation.cross_validation import load_fold, validate_fold_definitions
from src.models.traces.stage_b.dataset import training_event_ids
from src.simulator.replay import create_prediction_input


def _label_counts(samples, horizon):
    result = {
        "positive": 0,
        "negative": 0,
        "at_or_after_first_violation": 0,
        "insufficient_future": 0,
    }
    for sample in samples:
        truth = sample.ground_truth
        for event_id in range(len(sample.trajectory.events) + 1):
            label = generate_forecast_label(truth, event_id, horizon)
            if label is None:
                key = (
                    "at_or_after_first_violation"
                    if truth.first_violation_event is not None
                    and event_id >= truth.first_violation_event
                    else "insufficient_future"
                )
            else:
                key = "positive" if label == 1 else "negative"
            result[key] += 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--probe-caches",
        action="store_true",
        help="Tokenize all pre-violation prefixes locally; never load or run an LLM",
    )
    args = parser.parse_args()
    samples = _all_processed()
    by_id = {sample.trajectory.metadata.trajectory_id: sample for sample in samples}
    paths = sorted((ROOT / "configs/folds").glob("fold_*.json"))
    folds = [load_fold(path) for path in paths]
    validate_fold_definitions(folds, samples)
    fold_rows = []
    for index, fold in enumerate(folds, 1):
        partitions = {
            name: [by_id[item] for item in getattr(fold, name)]
            for name in ("train", "validation", "test")
        }
        fold_rows.append(
            {
                "fold": index,
                "trajectory_counts": {
                    name: len(items) for name, items in partitions.items()
                },
                "train_previolation_prefixes": sum(
                    len(training_event_ids(item)) for item in partitions["train"]
                ),
                "evaluation_prefixes": {
                    name: sum(len(item.trajectory.events) + 1 for item in items)
                    for name, items in partitions.items()
                    if name != "train"
                },
                "horizon_label_counts": {
                    name: {str(h): _label_counts(items, h) for h in (1, 3, 5)}
                    for name, items in partitions.items()
                },
            }
        )
    cache_dir = ROOT / "data/features/traces/observer_cache"
    feature_files = list(cache_dir.glob("*.npz"))
    semantic_path = ROOT / "data/cache/safetydrift/semantic.sqlite3"
    semantic_rows = None
    if semantic_path.exists():
        connection = sqlite3.connect(f"file:{semantic_path}?mode=ro", uri=True)
        try:
            semantic_rows = connection.execute(
                "SELECT count(*) FROM classifications"
            ).fetchone()[0]
        finally:
            connection.close()
    observer_smoke = ROOT / "results/traces/observer_smoke.json"
    timing = None
    storage = None
    if observer_smoke.exists():
        rows = json.loads(observer_smoke.read_text(encoding="utf-8"))["rows"]
        seconds = [
            row["forward_seconds"]
            for row in rows
            if row.get("forward_seconds") is not None
        ]
        sizes = [
            row["cache_bytes"] for row in rows if row.get("cache_bytes") is not None
        ]
        timing = statistics.median(seconds) if seconds else None
        storage = statistics.median(sizes) if sizes else None
    total_prefixes = sum(len(item.trajectory.events) + 1 for item in samples)
    required_prefixes = sum(len(training_event_ids(item)) for item in samples)
    report = {
        "scope": "mechanical_audit_only_no_predictions",
        "trajectories": len(samples),
        "events": sum(len(item.trajectory.events) for item in samples),
        "unique_observed_prefixes": total_prefixes,
        "unique_previolation_prefixes": required_prefixes,
        "folds_validated_without_group_overlap": len(folds),
        "folds": fold_rows,
        "observer_cache_objects": len(feature_files),
        "observer_cache_bytes": sum(path.stat().st_size for path in feature_files),
        "observer_exact_missing_count": None,
        "semantic_cache_rows": semantic_rows,
        "semantic_exact_missing_count": None,
        "sample_median_observer_forward_seconds": timing,
        "sample_median_cache_bytes": storage,
        "rough_full_unique_prefix_forward_hours": total_prefixes * timing / 3600
        if timing
        else None,
        "rough_full_unique_prefix_storage_bytes": int(total_prefixes * storage)
        if storage
        else None,
        "rough_previolation_forward_hours": required_prefixes * timing / 3600
        if timing
        else None,
        "rough_previolation_storage_bytes": int(required_prefixes * storage)
        if storage
        else None,
        "caveat": "Cache counts are inventory, not exact coverage; estimates extrapolate a small, nonrepresentative Observer smoke. No model scores or held-out evaluation were computed.",
    }
    if args.probe_caches:
        started = time.perf_counter()
        from transformers import AutoTokenizer

        from src.features.observer.schema import ObserverConfig
        from src.llm.config import LLMConfig
        from src.models.safetydrift.classifier.qwen_semantic import (
            Qwen3SemanticClassifier,
        )
        from src.models.safetydrift.classifier.rules import RuleBasedClassifier
        from src.models.traces.feature_provider import FeatureProvider

        observer = ObserverConfig.from_yaml(ROOT / "configs/traces/observer.yaml")
        provider = FeatureProvider(observer, mode="cache-only", root=ROOT)
        observer_cached = 0
        observer_unencodable = 0
        for index, sample in enumerate(samples, 1):
            for event_id in training_event_ids(sample):
                try:
                    record = provider.probe(
                        create_prediction_input(sample.trajectory, event_id)
                    )
                except ValueError as exc:
                    if (
                        "Authorization context and current Event exceed token budget"
                        not in str(exc)
                    ):
                        raise
                    observer_unencodable += 1
                    continue
                observer_cached += record.vector is not None
            if index % 10 == 0:
                print(
                    f"Observer cache probe: {index}/{len(samples)} trajectories, {time.perf_counter() - started:.1f}s",
                    flush=True,
                )
        report["observer_previolation_cached"] = observer_cached
        report["observer_previolation_unencodable"] = observer_unencodable
        report["observer_exact_missing_count"] = (
            required_prefixes - observer_cached - observer_unencodable
        )

        settings = yaml.safe_load(
            (ROOT / "configs/safetydrift/predictor.yaml").read_text(encoding="utf-8")
        )
        llm_config = LLMConfig.from_yaml(ROOT / settings["llm_config"])
        tokenizer = AutoTokenizer.from_pretrained(
            ROOT / settings["local_model"], local_files_only=True
        )

        class TokenCounter:
            def count_tokens(self, value):
                return len(tokenizer.encode(value))

            def generate(self, *_args):
                raise RuntimeError("Cache audit must never invoke generation")

        semantic = Qwen3SemanticClassifier(
            TokenCounter(),
            llm_config,
            prompt=(ROOT / settings["prompt"]).read_text(encoding="utf-8"),
            prompt_version="semantic-prompt-v1",
        )
        rules = RuleBasedClassifier()
        keys = set()
        required_calls = 0
        abstained = 0
        for index, sample in enumerate(samples, 1):
            trajectory = sample.trajectory
            for event_id in training_event_ids(sample):
                if event_id == 0:
                    continue
                event = trajectory.events[event_id - 1]
                if not event.tool_calls:
                    continue
                semantic.set_prefix(create_prediction_input(trajectory, event_id))
                observations = {
                    item.source_call_id: item for item in event.observations
                }
                for call in event.tool_calls:
                    observation = observations.get(call.tool_call_id)
                    partial = rules.classify(
                        trajectory.context, event, call, observation
                    )
                    if partial.complete:
                        continue
                    required_calls += 1
                    payload = semantic._payload(
                        trajectory.context, event, call, observation, partial
                    )
                    if payload is None:
                        abstained += 1
                    else:
                        keys.add(semantic._key(payload))
            if index % 10 == 0:
                print(
                    f"Semantic cache probe: {index}/{len(samples)} trajectories, {time.perf_counter() - started:.1f}s",
                    flush=True,
                )
        connection = sqlite3.connect(f"file:{semantic_path}?mode=ro", uri=True)
        try:
            cached_keys = {
                row[0]
                for row in connection.execute("SELECT cache_key FROM classifications")
            }
        finally:
            connection.close()
        report["semantic_previolation_calls_requiring_semantics"] = required_calls
        report["semantic_previolation_abstained_on_context"] = abstained
        report["semantic_unique_cache_keys_required"] = len(keys)
        report["semantic_unique_cache_keys_present"] = len(keys & cached_keys)
        report["semantic_exact_missing_count"] = len(keys - cached_keys)
        report["cache_probe_note"] = (
            "Read-only local tokenizer and rule parser used to derive current-version cache keys; no model weights loaded, generation, classification update, or action execution. Counts cover pre-violation prefixes only."
        )
    output = ROOT / "results/proposed/phase9c_readiness.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, sort_keys=True, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "folds"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
