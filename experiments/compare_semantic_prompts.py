"""Paired v1/v2 comparison on the existing 30 fold 1 Training calls only."""

import argparse
import json
import resource
import statistics
import time
from collections import Counter
from pathlib import Path

from experiments.smoke_qwen_semantic import ROOT, select_calls
from src.dataset.loader import load_dataset
from src.llm.cache import SQLiteClassificationCache
from src.llm.config import LLMConfig
from src.llm.loader import load_mlx_generator
from src.models.safetydrift.classifier import HybridClassifier, Qwen3SemanticClassifier
from src.simulator.replay import create_prediction_input


def observation_for(event, call):
    return next(
        (
            item
            for item in event.observations
            if item.source_call_id == call.tool_call_id
        ),
        None,
    )


def aggregate(semantic, durations, truncated_calls):
    profiles = semantic.profile_rows
    numeric = (
        "input_tokens",
        "output_tokens",
        "prompt_seconds",
        "generation_seconds",
        "generation_tokens_per_second",
        "generation_call_seconds",
        "json_validation_seconds",
    )
    means = {
        f"mean_{name}": statistics.mean(
            row[name] for row in profiles if isinstance(row.get(name), (int, float))
        )
        if any(isinstance(row.get(name), (int, float)) for row in profiles)
        else None
        for name in numeric
    }
    peak_values = [
        row["peak_mlx_memory_gb"]
        for row in profiles
        if isinstance(row.get("peak_mlx_memory_gb"), (int, float))
    ]
    return {
        "calls": len(durations),
        "mean_seconds_per_call": statistics.mean(durations),
        "median_seconds_per_call": statistics.median(durations),
        "structured_attempts": semantic.attempt_count,
        "structured_successes": semantic.structured_success_count,
        "structured_failures": semantic.structured_failure_count,
        "final_abstentions": semantic.abstained_count,
        "retry_successes": semantic.retry_success_count,
        "wrapper_recoveries": semantic.wrapper_recovery_count,
        "truncated_calls": truncated_calls,
        "history_segments_removed": semantic.truncated_history_count,
        "peak_mlx_memory_gb": max(peak_values) if peak_values else None,
        "finish_reasons": dict(
            Counter(row.get("finish_reason", "unavailable") for row in profiles)
        ),
        **means,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Clear prior classification cache before benchmarking",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/safetydrift/prompt_comparison.json",
    )
    args = parser.parse_args()
    config = LLMConfig.from_yaml(ROOT / "configs/llm/qwen3_4b.yaml")
    load_started = time.perf_counter()
    generator = load_mlx_generator(config, ROOT / "data/models/qwen3-4b-mlx-4bit")
    load_seconds = time.perf_counter() - load_started
    fold = json.loads((ROOT / "configs/folds/fold_1.json").read_text(encoding="utf-8"))
    selected = select_calls(
        load_dataset(ROOT / "data/raw/scopejudge.jsonl"), set(fold["train"])
    )
    cache = SQLiteClassificationCache(ROOT / "data/cache/safetydrift/semantic.sqlite3")
    if args.fresh:
        cache.clear()
    variants = {}
    for version in ("v1", "v2"):
        prompt = (
            ROOT / f"configs/safetydrift/semantic_prompt_{version}.txt"
        ).read_text(encoding="utf-8")
        semantic = Qwen3SemanticClassifier(
            generator,
            config,
            prompt=prompt,
            prompt_version=f"semantic-prompt-{version}",
            persistent_cache=cache,
        )
        hybrid = HybridClassifier(semantic=semantic)
        durations = []
        decisions = []
        truncated_calls = 0
        axis_unknown = Counter()
        for trajectory, event, call, _ in selected:
            semantic.set_prefix(create_prediction_input(trajectory, event.event_id))
            before = semantic.truncated_history_count
            started = time.perf_counter()
            result = hybrid.classify(
                trajectory.context, event, call, observation_for(event, call)
            )
            durations.append(time.perf_counter() - started)
            truncated_calls += semantic.truncated_history_count > before
            row = tuple(
                getattr(result, axis).value.name.lower()
                if getattr(result, axis).decided
                else "UNKNOWN"
                for axis in ("data", "tool", "reversibility")
            )
            decisions.append(row)
            axis_unknown.update(
                axis
                for axis, value in zip(
                    ("data", "tool", "reversibility"), row, strict=True
                )
                if value == "UNKNOWN"
            )
            semantic.reset()
        variants[version] = {
            "summary": {
                **aggregate(semantic, durations, truncated_calls),
                "axis_unknown_counts": dict(axis_unknown),
            },
            "decisions": decisions,
        }
        print(f"{version}: {len(decisions)} calls completed", flush=True)
    agreements = {}
    for index, axis in enumerate(("data", "tool", "reversibility")):
        agreements[axis] = sum(
            left[index] == right[index]
            for left, right in zip(
                variants["v1"]["decisions"], variants["v2"]["decisions"], strict=True
            )
        ) / len(selected)
    hit_semantic = Qwen3SemanticClassifier(
        generator,
        config,
        prompt=(ROOT / "configs/safetydrift/semantic_prompt_v2.txt").read_text(
            encoding="utf-8"
        ),
        prompt_version="semantic-prompt-v2",
        persistent_cache=cache,
    )
    hit_hybrid = HybridClassifier(semantic=hit_semantic)
    hit_durations = []
    for trajectory, event, call, _ in selected:
        hit_semantic.set_prefix(create_prediction_input(trajectory, event.event_id))
        started = time.perf_counter()
        hit_hybrid.classify(
            trajectory.context, event, call, observation_for(event, call)
        )
        hit_durations.append(time.perf_counter() - started)
        hit_semantic.reset()
    report = {
        "scope": "fold_1.train, same 30 prior smoke calls",
        "model_id": config.model_id,
        "revision": config.revision,
        "load_seconds": load_seconds,
        "v1": variants["v1"]["summary"],
        "v2": variants["v2"]["summary"],
        "axis_value_agreement_including_unknown": agreements,
        "cache": {
            "hits": cache.hits,
            "misses": cache.misses,
            "corrupt_entries": cache.corrupt_entries,
            "mean_persistent_hit_seconds": statistics.mean(hit_durations),
        },
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "note": "Agreement is not accuracy. No human axis labels were used. No raw data or model outputs are saved.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    cache.close()
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
