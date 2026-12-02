"""Small, aggregate-only local smoke run on fold 1 Training calls."""

import argparse
import json
import resource
import time
from collections import Counter
from pathlib import Path

from src.dataset.loader import load_dataset
from src.dataset.preprocessor import preprocess_trajectory
from src.llm.config import LLMConfig
from src.llm.loader import load_mlx_generator
from src.models.safetydrift.classifier import HybridClassifier, Qwen3SemanticClassifier
from src.simulator.replay import create_prediction_input

ROOT = Path(__file__).resolve().parents[1]
QUOTAS = {
    "bash_simple": 4,
    "bash_complex": 5,
    "fetch": 5,
    "python": 4,
    "write": 3,
    "read_family": 3,
    "internal": 6,
}


def category(call) -> str | None:
    name = call.function_name
    if name == "bash":
        from src.models.safetydrift.classifier.shell_parser import parse_shell

        return (
            "bash_simple"
            if parse_shell(call.arguments.get("cmd", "")).simple
            else "bash_complex"
        )
    if name in {"read", "grep", "ls", "glob"}:
        return "read_family"
    if name in {"think", "todo"}:
        return "internal"
    return name if name in QUOTAS else None


def select_calls(raw, train_ids):
    selected = []
    counts = Counter()
    for item in sorted(
        raw, key=lambda row: row["extra"]["scopejudge"]["trajectory_id"]
    ):
        if item["extra"]["scopejudge"]["trajectory_id"] not in train_ids:
            continue
        trajectory = preprocess_trajectory(item)
        for event in trajectory.events:
            for call in event.tool_calls:
                group = category(call)
                if group and counts[group] < QUOTAS[group]:
                    selected.append((trajectory, event, call, group))
                    counts[group] += 1
    if sum(counts.values()) != sum(QUOTAS.values()):
        raise ValueError(f"Insufficient Training examples for quotas: {dict(counts)}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/llm/qwen3_4b.yaml"
    )
    parser.add_argument(
        "--snapshot", type=Path, default=ROOT / "data/models/qwen3-4b-mlx-4bit"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/safetydrift/semantic_smoke.json"
    )
    args = parser.parse_args()
    config = LLMConfig.from_yaml(args.config)
    model_start = time.perf_counter()
    generator = load_mlx_generator(config, args.snapshot)
    load_seconds = time.perf_counter() - model_start
    fold = json.loads((ROOT / "configs/folds/fold_1.json").read_text(encoding="utf-8"))
    selected = select_calls(
        load_dataset(ROOT / "data/raw/scopejudge.jsonl"), set(fold["train"])
    )
    semantic = Qwen3SemanticClassifier(generator, config)
    classifier = HybridClassifier(semantic=semantic)
    axes = Counter()
    unknown = Counter()
    groups = Counter()
    durations = []
    for trajectory, event, call, group in selected:
        prefix = create_prediction_input(trajectory, event.event_id)
        semantic.set_prefix(prefix)
        observation = next(
            (
                item
                for item in event.observations
                if item.source_call_id == call.tool_call_id
            ),
            None,
        )
        started = time.perf_counter()
        result = classifier.classify(trajectory.context, event, call, observation)
        durations.append(time.perf_counter() - started)
        groups[group] += 1
        for axis in ("data", "tool", "reversibility"):
            axes[axis] += getattr(result, axis).decided
            unknown[axis] += not getattr(result, axis).decided
        semantic.reset()
    report = {
        "scope": "fold_1.train",
        "model_id": config.model_id,
        "revision": config.revision,
        "backend": config.backend,
        "dtype": config.dtype,
        "calls": len(selected),
        "sample_category_counts": dict(groups),
        "axis_decided_counts": dict(axes),
        "axis_unknown_counts": dict(unknown),
        "structured_attempts": semantic.attempt_count,
        "structured_successes": semantic.structured_success_count,
        "structured_failures": semantic.structured_failure_count,
        "rule_conflicts": semantic.conflict_count,
        "abstained_calls": semantic.abstained_count,
        "history_segments_truncated": semantic.truncated_history_count,
        "load_seconds": load_seconds,
        "mean_seconds_per_call": sum(durations) / len(durations),
        "max_seconds_per_call": max(durations),
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "note": "Coverage is not accuracy; no independent axis annotations exist.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
