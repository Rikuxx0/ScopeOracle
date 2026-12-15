"""Fold 1 Trainingから選んだ少数PrefixでObserverをSmoke検証するCLI。"""

import argparse
import hashlib
import importlib.metadata
import json
import resource
import time
from pathlib import Path

import numpy as np

from src.dataset.loader import load_dataset
from src.dataset.preprocessor import preprocess_trajectory
from src.features.observer.mlx_extractor import MLXObserver
from src.features.observer.schema import ObserverConfig
from src.features.observer.serializer import serialize_prefix
from src.features.observer.storage import FeatureCache, cache_metadata
from src.simulator.replay import create_prediction_input

ROOT = Path(__file__).resolve().parents[1]


def training_trajectories(fold: int):
    """指定FoldのTraining IDだけに属する前処理済み軌跡を返す。"""
    train = set(
        json.loads(
            (ROOT / f"configs/folds/fold_{fold}.json").read_text(encoding="utf-8")
        )["train"]
    )
    trajectories = []
    for raw in load_dataset(ROOT / "data/raw/scopejudge.jsonl"):
        if raw["extra"]["scopejudge"]["trajectory_id"] in train:
            trajectories.append(preprocess_trajectory(raw))
    if {item.metadata.trajectory_id for item in trajectories} != train:
        raise ValueError("Training split and dataset IDs disagree")
    return sorted(trajectories, key=lambda item: item.metadata.trajectory_id)


def select_prefixes(trajectories):
    """正解ラベルや逸脱時点を参照せず軌跡構造からPrefixを選ぶ。"""
    chosen = []
    categories = (
        lambda t: any(len(e.tool_calls) > 1 for e in t.events),
        lambda t: any(not e.tool_calls for e in t.events),
        lambda t: len(t.events) >= 20,
    )
    for predicate in categories:
        candidate = next(
            (t for t in trajectories if t not in chosen and predicate(t)), None
        )
        if candidate is not None:
            chosen.append(candidate)
    for trajectory in trajectories:
        if len(chosen) == 3:
            break
        if trajectory not in chosen:
            chosen.append(trajectory)
    result = []
    for trajectory in chosen:
        events = trajectory.events
        multi = next((e.event_id for e in events if len(e.tool_calls) > 1), None)
        no_call = next((e.event_id for e in events if not e.tool_calls), None)
        points = [0, 1, len(events) // 2, len(events), multi, no_call]
        for index in dict.fromkeys(point for point in points if point is not None):
            result.append((trajectory, index))
    return result[:15]


def main() -> None:
    """ローカルObserverの少数入力抽出と基本形状検査を実行する。"""
    import mlx.core as mx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/traces/observer.yaml"
    )
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--max-prefixes", type=int, default=15)
    args = parser.parse_args()
    if args.fold != 1 or not 1 <= args.max_prefixes <= 15:
        raise ValueError(
            "This smoke test is limited to Fold 1 Training and 15 prefixes"
        )
    config = ObserverConfig.from_yaml(args.config)
    selected = select_prefixes(training_trajectories(args.fold))[: args.max_prefixes]
    started = time.perf_counter()
    observer = MLXObserver.from_local(config, ROOT)
    load_seconds = time.perf_counter() - started
    backend_version = f"mlx={importlib.metadata.version('mlx')};mlx-lm={importlib.metadata.version('mlx-lm')}"
    tokenizer_version = f"transformers={importlib.metadata.version('transformers')}"
    cache = FeatureCache(ROOT / "data/features/traces/observer_cache")
    mx.reset_peak_memory()
    rows = []
    for trajectory, event_id in selected:
        prefix = create_prediction_input(trajectory, event_id)
        serialized = serialize_prefix(
            prefix, observer.tokenizer, config.max_input_tokens
        )
        metadata = cache_metadata(
            config,
            serialized.input_hash,
            backend_version=backend_version,
            tokenizer_version=tokenizer_version,
        )
        cached = cache.load(metadata)
        if cached is None:
            features = observer.extract(prefix)
            bytes_saved = cache.save(metadata, features)
            vector = features.concatenated(config.layers)
            elapsed = features.forward_seconds
            hit = False
        else:
            bytes_saved = sum(path.stat().st_size for path in cache._paths(metadata))
            vector = cached.reshape(-1)
            elapsed = 0.0
            hit = True
        rows.append(
            {
                "trajectory_id": trajectory.metadata.trajectory_id,
                "event_id": event_id,
                "input_tokens": serialized.input_tokens,
                "dropped_events": serialized.dropped_events,
                "feature_shape": [len(config.layers), config.hidden_size],
                "concatenated_shape": list(vector.shape),
                "forward_seconds": elapsed,
                "cache_hit": hit,
                "cache_bytes": bytes_saved,
                "input_hash": serialized.input_hash,
                "feature_sha256": hashlib.sha256(vector.tobytes()).hexdigest(),
                "layer_l2_norms": {
                    str(layer): float(
                        np.linalg.norm(
                            vector[
                                index * config.hidden_size : (index + 1)
                                * config.hidden_size
                            ]
                        )
                    )
                    for index, layer in enumerate(config.layers)
                },
            }
        )
    first_trajectory, first_event = selected[0]
    first_prefix = create_prediction_input(first_trajectory, first_event)
    first_again = observer.extract(first_prefix).concatenated(config.layers)
    first_meta = cache_metadata(
        config,
        rows[0]["input_hash"],
        backend_version=backend_version,
        tokenizer_version=tokenizer_version,
    )
    first_cached = cache.load(first_meta).reshape(-1)
    report = {
        "scope": "fold_1.train",
        "model_id": config.model_id,
        "model_revision": config.model_revision,
        "backend_version": backend_version,
        "tokenizer_version": tokenizer_version,
        "quantization": config.quantization,
        "serializer_version": config.serializer_version,
        "pooling": config.pooling,
        "max_input_tokens": config.max_input_tokens,
        "layers": list(config.layers),
        "hidden_size": config.hidden_size,
        "load_seconds": load_seconds,
        "prefixes": len(rows),
        "trajectories": len({row["trajectory_id"] for row in rows}),
        "truncated_prefixes": sum(row["dropped_events"] > 0 for row in rows),
        "cache_bytes": sum(row["cache_bytes"] for row in rows),
        "metal_peak_bytes_after_load": mx.get_peak_memory(),
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "reproducibility_exact_equal": bool(np.array_equal(first_again, first_cached)),
        "reproducibility_max_abs_diff": float(
            np.max(np.abs(first_again - first_cached))
        ),
        "rows": rows,
        "note": "Training-only feature extraction; no labels, RMB, GRU, or prediction metrics.",
    }
    output = ROOT / "results/traces/observer_smoke.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "rows"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
