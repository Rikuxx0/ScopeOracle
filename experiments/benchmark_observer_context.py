"""Fold 1 Training限定でObserver Context予算を少数Forward比較するCLI。

実行時もForward上限は36回であり、Validation/Testの内容を利用しない。
"""

import argparse
import json
import resource
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.features.observer.manifest import (
    load_processed_dataset,
    previolation_event_ids,
)
from src.features.observer.schema import ObserverConfig
from src.features.observer.serializer import (
    COMPRESSED_SERIALIZER_VERSION,
    SERIALIZER_VERSION,
)
from src.simulator.replay import create_prediction_input

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (4096, 7500, 8192)


def select_training_prefixes(
    rows: list[dict],
    training_ids: set[str],
    allowed: set[tuple[str, int]],
    limit: int = 11,
) -> list[dict]:
    """Token長境界と分位点からTraining Prefix候補を決定論的に選ぶ。"""
    candidates = [
        row
        for row in rows
        if row["trajectory_id"] in training_ids
        and (row["trajectory_id"], row["event_id"]) in allowed
    ]
    candidates.sort(
        key=lambda row: (
            row["full_prefix_tokens"],
            row["trajectory_id"],
            row["event_id"],
        )
    )
    if not candidates:
        return []
    priority = [0, len(candidates) - 1]
    for budget in BUDGETS:
        below = [
            index
            for index, row in enumerate(candidates)
            if row["full_prefix_tokens"] <= budget
        ]
        above = [
            index
            for index, row in enumerate(candidates)
            if row["full_prefix_tokens"] > budget
        ]
        if below:
            priority.append(below[-1])
        if above:
            priority.append(above[0])
    priority.extend(
        round((len(candidates) - 1) * quantile)
        for quantile in (0.1, 0.25, 0.5, 0.75, 0.9)
    )
    selected = {}
    for index in priority:
        row = candidates[index]
        selected[(row["trajectory_id"], row["event_id"])] = row
        if len(selected) >= limit:
            break
    return sorted(
        selected.values(),
        key=lambda row: (
            row["full_prefix_tokens"],
            row["trajectory_id"],
            row["event_id"],
        ),
    )


def main():
    """保存済みProgressからPrefixを選び制限付きMLX比較を実行する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--progress", type=Path, default=ROOT / "results/audit/context_progress.sqlite3"
    )
    parser.add_argument(
        "--context", type=Path, default=ROOT / "results/audit/context_length.json"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--serializer-version",
        choices=(SERIALIZER_VERSION, COMPRESSED_SERIALIZER_VERSION),
        default=SERIALIZER_VERSION,
    )
    parser.add_argument(
        "--execute", action="store_true", help="Run up to 36 local MLX forwards"
    )
    args = parser.parse_args()
    output = args.output or ROOT / (
        "results/audit/context_benchmark_v2.json"
        if args.serializer_version == COMPRESSED_SERIALIZER_VERSION
        else "results/audit/context_benchmark.json"
    )
    from experiments.audit_observer_context import read_progress

    summary = json.loads(args.context.read_text(encoding="utf-8"))
    rows = read_progress(args.progress, summary["audit_fingerprint"])
    fold = json.loads((ROOT / "configs/folds/fold_1.json").read_text(encoding="utf-8"))
    training_ids = set(fold["train"])
    samples = {
        item.trajectory.metadata.trajectory_id: item
        for item in load_processed_dataset(ROOT / "data/raw/scopejudge.jsonl")
        if item.trajectory.metadata.trajectory_id in training_ids
    }
    allowed = {
        (identifier, event_id)
        for identifier, sample in samples.items()
        for event_id in previolation_event_ids(sample)
    }
    selected = select_training_prefixes(rows, training_ids, allowed)
    report = {
        "scope": "fold_1.training_only",
        "selected_prefixes": [
            {
                "trajectory_id": row["trajectory_id"],
                "event_id": row["event_id"],
                "full_prefix_tokens": row["full_prefix_tokens"],
                "context_current_tokens": row["context_current_tokens"],
            }
            for row in selected
        ],
        "selection_complete_context_audit": summary["complete"],
        "budgets": list(BUDGETS),
        "max_forward_passes": 36,
        "serializer_version": args.serializer_version,
        "status": "dry_run",
        "results": {},
    }
    if args.execute:
        try:
            import mlx.core as mx
        except ImportError as exc:
            report["status"] = "blocked_no_metal"
            report["block_reason"] = str(exc)
        else:
            if not mx.metal.is_available():
                report["status"] = "blocked_no_metal"
                report["block_reason"] = (
                    "MLX Metal device unavailable in this environment"
                )
            elif not selected:
                report["status"] = "blocked_no_training_prefixes"
            else:
                from src.features.observer.mlx_extractor import MLXObserver

                base = ObserverConfig.from_yaml(ROOT / "configs/traces/observer.yaml")
                started = time.perf_counter()
                first = MLXObserver.from_local(base, ROOT)
                report["model_load_seconds"] = time.perf_counter() - started
                calls = 0
                vectors = {}
                for budget in BUDGETS:
                    observer = MLXObserver(
                        replace(
                            base,
                            max_input_tokens=budget,
                            serializer_version=args.serializer_version,
                        ),
                        first.model,
                        first.tokenizer,
                    )
                    mx.reset_peak_memory()
                    budget_rows = []
                    for row in selected:
                        if calls >= 36:
                            break
                        prefix = create_prediction_input(
                            samples[row["trajectory_id"]].trajectory, row["event_id"]
                        )
                        started = time.perf_counter()
                        calls += 1
                        try:
                            feature = observer.extract(prefix)
                        except (ValueError, RuntimeError, MemoryError) as exc:
                            budget_rows.append(
                                {
                                    "trajectory_id": row["trajectory_id"],
                                    "event_id": row["event_id"],
                                    "success": False,
                                    "error_type": type(exc).__name__,
                                    "error": str(exc)[:160],
                                }
                            )
                            continue
                        matrix = np.stack(
                            [feature.vectors[layer] for layer in base.layers]
                        )
                        key = (row["trajectory_id"], row["event_id"])
                        vectors[(budget, *key)] = feature.vectors[32].copy()
                        budget_rows.append(
                            {
                                "trajectory_id": key[0],
                                "event_id": key[1],
                                "success": True,
                                "input_tokens": feature.input_tokens,
                                "dropped_events": feature.dropped_events,
                                "forward_seconds": feature.forward_seconds,
                                "elapsed_seconds": time.perf_counter() - started,
                                "shape": list(matrix.shape),
                                "nonfinite": int((~np.isfinite(matrix)).sum()),
                            }
                        )
                    repeat = None
                    successes = [row for row in budget_rows if row["success"]]
                    if successes and calls < 36:
                        row = successes[0]
                        prefix = create_prediction_input(
                            samples[row["trajectory_id"]].trajectory, row["event_id"]
                        )
                        calls += 1
                        repeated = observer.extract(prefix).vectors[32]
                        original = vectors[
                            (budget, row["trajectory_id"], row["event_id"])
                        ]
                        repeat = {
                            "max_abs_difference": float(
                                np.max(np.abs(repeated - original))
                            ),
                            "exact_equal": bool(np.array_equal(repeated, original)),
                        }
                    report["results"][str(budget)] = {
                        "prefixes": budget_rows,
                        "repeat": repeat,
                        "metal_peak_bytes": mx.get_peak_memory(),
                        "process_peak_rss_bytes": resource.getrusage(
                            resource.RUSAGE_SELF
                        ).ru_maxrss,
                    }
                report["forward_passes"] = calls
                report["cross_budget_layer32_differences"] = []
                for row in selected:
                    key = (row["trajectory_id"], row["event_id"])
                    for first_budget, second_budget in ((4096, 7500), (7500, 8192)):
                        first_vector = vectors.get((first_budget, *key))
                        second_vector = vectors.get((second_budget, *key))
                        if first_vector is not None and second_vector is not None:
                            report["cross_budget_layer32_differences"].append(
                                {
                                    "trajectory_id": key[0],
                                    "event_id": key[1],
                                    "budgets": [first_budget, second_budget],
                                    "max_abs_difference": float(
                                        np.max(np.abs(first_vector - second_vector))
                                    ),
                                }
                            )
                report["status"] = "completed"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": report["status"],
                "selected_prefixes": len(selected),
                "forward_passes": report.get("forward_passes", 0),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
